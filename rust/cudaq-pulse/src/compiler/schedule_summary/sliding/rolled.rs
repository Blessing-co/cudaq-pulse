// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::module::TimedDetail;

use super::{
    BTreeMap, BTreeSet, Error, LaneWitness, REPLAY_WORK, Slide, Steps, Window, add_shift,
    describe_wait, describe_waits, local, shared_message, sweep_projected,
};

const MAX_ROWS: i128 = 64;

pub(crate) enum RolledSliding {
    Counted(Option<String>),
    NeedsReplay,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Node {
    Segment(i64),
    Block(usize, i64),
}

struct Repeated<'a> {
    first: i64,
    step: i64,
    end: i64,
    copies: i64,
    period: i64,
    body: Vec<Window<'a>>,
    heads: BTreeMap<i64, i64>,
}

impl Repeated<'_> {
    fn head(&self, segment: i64) -> Option<i64> {
        let anchor = if segment >= self.first {
            self.first - self.step + (segment - self.first) % self.step
        } else {
            segment
        };
        self.heads.get(&anchor).copied()
    }
}

struct Block<'a> {
    last: i64,
    range: Option<i128>,
    body: Vec<Window<'a>>,
}

struct Projection<'a> {
    windows: Vec<Window<'a>>,
    slides: Vec<Slide>,
    counted: BTreeMap<usize, Steps>,
}

pub(crate) fn rolled_shared_tone_violation(
    preview: &TimedDetail,
    indices: &[usize],
    label: &str,
    limit: usize,
) -> Result<RolledSliding, Error> {
    let Ok(limit) = i64::try_from(limit) else {
        return Ok(RolledSliding::Counted(None));
    };
    rolled_violation(
        preview,
        indices,
        limit,
        |index| {
            let event = preview.events.get(index)?;
            Some((event.timing.start?, event.timing.end?))
        },
        |found, cause| shared_message(found, label, limit, cause),
    )
}

pub(super) fn rolled_violation(
    preview: &TimedDetail,
    indices: &[usize],
    limit: i64,
    span: impl Fn(usize) -> Option<(i64, i64)>,
    message: impl FnOnce(&LaneWitness, &str) -> String,
) -> Result<RolledSliding, Error> {
    let Some((played, repeats, blocks)) = identify_blocks(preview, indices, span) else {
        return Ok(RolledSliding::NeedsReplay);
    };
    for precise in [false, true] {
        let Some(graph) = project(preview, &played, &repeats, &blocks, precise) else {
            return Ok(RolledSliding::NeedsReplay);
        };
        let Some(found) = sweep_projected(
            &graph.windows,
            graph.slides,
            graph.counted,
            limit,
            REPLAY_WORK,
        )?
        else {
            return Ok(RolledSliding::Counted(None));
        };
        if precise {
            let Some(cause) = rolled_cause(preview, &played, &repeats) else {
                return Ok(RolledSliding::NeedsReplay);
            };
            return Ok(RolledSliding::Counted(Some(message(&found, &cause))));
        }
    }
    unreachable!("the second sweep returns a decision");
}

type Blocks<'a> = BTreeMap<(usize, i64), Block<'a>>;
type CompactInput<'a> = (Vec<Window<'a>>, Vec<Repeated<'a>>, Blocks<'a>);

fn identify_blocks<'a>(
    preview: &'a TimedDetail,
    indices: &[usize],
    span: impl Fn(usize) -> Option<(i64, i64)>,
) -> Option<CompactInput<'a>> {
    let metadata = preview.segments.as_ref()?;
    if preview.repeats.len() != metadata.skips.len()
        || preview
            .repeats
            .iter()
            .any(|row| row.period_cycles.is_none())
    {
        return None;
    }
    let played = indices
        .iter()
        .map(|&index| {
            let event = preview.events.get(index)?;
            let (start, end) = span(index)?;
            Some(Window {
                segment: usize::try_from(event.segment).ok()?,
                start,
                end,
                conditions: &event.conditions,
            })
        })
        .collect::<Option<Vec<_>>>()?;

    let mut repeats = Vec::new();
    let mut blocks = BTreeMap::new();
    for (repeat, skip) in preview.repeats.iter().zip(&metadata.skips) {
        let begin = indices.partition_point(|&index| index < repeat.range.start);
        let end = indices.partition_point(|&index| index < repeat.range.end);
        if skip.step == 0 && begin == end {
            continue;
        }
        let period = repeat.period_cycles.filter(|&period| period > 0)?;
        if repeat.iteration_depth != 0
            || skip.copies != repeat.copies - 1
            || skip.step <= 0
            || usize::try_from(skip.step).ok()? > metadata.boundaries.len()
        {
            return None;
        }
        for &index in &indices[begin..end] {
            let event = &preview.events[index];
            let earlier = &preview.events[index.checked_sub(repeat.range.len())?];
            if earlier.kind != event.kind
                || event.segment.checked_sub(earlier.segment)? != skip.step
            {
                return None;
            }
        }

        let number = repeats.len();
        let first_anchor = skip.first.checked_sub(skip.step)?;
        let mut heads = BTreeMap::new();
        for anchor in first_anchor..skip.first {
            let boundary = metadata.boundaries.get(&anchor)?;
            let head = heads.get(&boundary.previous).copied().unwrap_or(anchor);
            heads.insert(anchor, head);
            let block = blocks.entry((number, head)).or_insert_with(|| Block {
                last: anchor,
                range: Some(0),
                body: Vec::new(),
            });
            block.last = anchor;
            block.range = add_shift(block.range, boundary.shift);
        }
        let repeated = Repeated {
            first: skip.first,
            step: skip.step,
            end: skip.end,
            copies: skip.copies,
            period,
            body: played[begin..end].to_vec(),
            heads,
        };
        for &pulse in &repeated.body {
            let id = i64::try_from(pulse.segment).ok()?.checked_add(skip.step)?;
            let head = repeated.head(id)?;
            blocks.get_mut(&(number, head))?.body.push(pulse);
        }
        repeats.push(repeated);
    }
    Some((played, repeats, blocks))
}

fn project<'a>(
    preview: &TimedDetail,
    played: &[Window<'a>],
    repeats: &[Repeated<'a>],
    blocks: &Blocks<'a>,
    precise: bool,
) -> Option<Projection<'a>> {
    let boundaries = &preview.segments.as_ref()?.boundaries;
    let mut nodes = BTreeMap::<(i64, u8, i64), Node>::from([((0, 0, 0), Node::Segment(0))]);
    for (&id, boundary) in boundaries {
        nodes.insert((id, 0, 0), Node::Segment(id));
        nodes.insert((boundary.previous, 0, 0), Node::Segment(boundary.previous));
    }
    for pulse in played {
        let id = i64::try_from(pulse.segment).ok()?;
        nodes.insert((id, 0, 0), Node::Segment(id));
    }
    for (&(number, head), block) in blocks {
        nodes.insert((block.last, 1, head), Node::Block(number, head));
    }
    if nodes.len() > REPLAY_WORK {
        return None;
    }
    let places: BTreeMap<_, _> = nodes
        .values()
        .enumerate()
        .map(|(index, &node)| (node, index))
        .collect();
    let mut slides = Vec::with_capacity(nodes.len());
    let mut counted = BTreeMap::<usize, Steps>::new();
    let mut budget = REPLAY_WORK;
    for &node in nodes.values() {
        let at = slides.len();
        if node == Node::Segment(0) {
            slides.push(Slide {
                home: 0,
                parent: None,
                range: Some(0),
            });
            continue;
        }
        let (parent, range, kept) = match node {
            Node::Block(number, head) => {
                let block = blocks.get(&(number, head))?;
                let repeat = &repeats[number];
                let counts = block_steps(block, repeat, precise, &mut budget)?;
                let kept = !counts.is_empty();
                if kept {
                    counted.insert(at, counts);
                }
                (
                    Node::Segment(block.last),
                    times(block.range, repeat.copies),
                    kept,
                )
            }
            Node::Segment(id) => {
                if let Some(boundary) = boundaries.get(&id) {
                    (Node::Segment(boundary.previous), boundary.shift, false)
                } else {
                    let number = repeats
                        .iter()
                        .position(|repeat| (repeat.first..repeat.end).contains(&id))?;
                    let repeat = &repeats[number];
                    let head = repeat.head(id)?;
                    let block = blocks.get(&(number, head))?;
                    (
                        Node::Block(number, head),
                        times(block.range, repeat.copies),
                        false,
                    )
                }
            }
        };
        let parent = slides.get(*places.get(&parent)?)?.home;
        let home = if range == Some(0) && !kept {
            parent
        } else {
            at
        };
        slides.push(Slide {
            home,
            parent: Some(parent),
            range,
        });
    }

    let mut windows = played
        .iter()
        .map(|&pulse| {
            let id = i64::try_from(pulse.segment).ok()?;
            Some(Window {
                segment: *places.get(&Node::Segment(id))?,
                ..pulse
            })
        })
        .collect::<Option<Vec<_>>>()?;
    for repeat in repeats {
        for &pulse in &repeat.body {
            let next = i64::try_from(pulse.segment)
                .ok()?
                .checked_add(repeat.step)?;
            if next < repeat.first {
                let at = *places.get(&Node::Segment(next))?;
                windows.push(Window {
                    segment: at,
                    ..shifted(pulse, repeat.period, 1)?
                });
            }
        }
    }
    Some(Projection {
        windows,
        slides,
        counted,
    })
}

fn times(range: Option<i128>, copies: i64) -> Option<i128> {
    range.map(|range| range * i128::from(copies))
}

fn shifted(pulse: Window<'_>, period: i64, copy: i64) -> Option<Window<'_>> {
    let by = period.checked_mul(copy)?;
    Some(Window {
        start: pulse.start.checked_add(by)?,
        end: pulse.end.checked_add(by)?,
        ..pulse
    })
}

fn block_steps(
    block: &Block<'_>,
    repeat: &Repeated<'_>,
    precise: bool,
    budget: &mut usize,
) -> Option<Steps> {
    let first = block.body.iter().map(|pulse| pulse.start).min();
    let last = block.body.iter().map(|pulse| pulse.end).max();
    let Some((first, last)) = first.zip(last) else {
        return Some(Vec::new());
    };
    let period = i128::from(repeat.period);
    let reach = i128::from(last) - i128::from(first);
    let rows = ((reach + period - 1) / period) + 1;
    if !(1..=MAX_ROWS).contains(&rows) {
        return None;
    }
    let rows = rows as i64;
    let length = block.body.len().checked_mul(rows as usize)?;
    *budget = budget.checked_sub(length)?;
    let mut samples = Vec::with_capacity(length);
    for row in 0..rows {
        for &pulse in &block.body {
            let segment = i64::try_from(pulse.segment)
                .ok()?
                .checked_add(row.checked_mul(repeat.step)?)?;
            samples.push((segment, shifted(pulse, repeat.period, row)?));
        }
    }
    samples.sort_unstable_by_key(|(segment, pulse)| (*segment, pulse.start));
    let (mut ended, mut before, mut upto) = (0, -1, 0);
    for (segment, pulse) in &samples {
        if *segment != before {
            ended = ended.max(upto);
            before = *segment;
        }
        if pulse.start < ended {
            return None;
        }
        upto = upto.max(pulse.end);
    }
    let highest = local(samples.iter().map(|(_, pulse)| pulse).collect(), budget)
        .ok()?
        .into_iter()
        .map(|(_, count)| count)
        .max()
        .unwrap_or(0);
    let mut held = Vec::with_capacity(block.body.len());
    for &pulse in &block.body {
        let next = i64::try_from(pulse.segment)
            .ok()?
            .checked_add(repeat.step)?;
        let first_copy = if next < repeat.first { 2 } else { 1 };
        if first_copy <= repeat.copies {
            held.push((pulse, first_copy));
        }
    }
    if held.is_empty() {
        return Some(Vec::new());
    }
    if precise {
        exact_edges(&held, repeat, rows, highest, budget)
    } else {
        let mut first = None::<i128>;
        let mut last = None::<i128>;
        for (pulse, copy) in held {
            let start = i128::from(pulse.start) + period * i128::from(copy);
            let end = i128::from(pulse.end) + period * i128::from(repeat.copies);
            if start < end {
                first = Some(first.map_or(start, |first| first.min(start)));
                last = Some(last.map_or(end, |last| last.max(end)));
            }
        }
        Some(
            first
                .zip(last)
                .map_or_else(Vec::new, |(first, last)| vec![(first, highest), (last, 0)]),
        )
    }
}

fn exact_edges(
    held: &[(Window<'_>, i64)],
    repeat: &Repeated<'_>,
    rows: i64,
    highest: i64,
    budget: &mut usize,
) -> Option<Steps> {
    let period = i128::from(repeat.period);
    let begin = i128::from(held.iter().map(|(pulse, _)| pulse.start).min()?);
    let end = i128::from(held.iter().map(|(pulse, _)| pulse.end).max()?);
    let head_end = begin + i128::from(rows + 2) * period;
    let tail_start = end + (i128::from(repeat.copies) - i128::from(rows + 1)) * period;
    if head_end >= tail_start {
        return copy_steps(held, repeat.period, 1, repeat.copies, budget);
    }
    let mut steps = copy_steps(held, repeat.period, 1, rows + 1, budget)?;
    steps.retain(|&(cycle, _)| cycle < head_end);
    steps.push((head_end, highest));
    let tail = copy_steps(
        held,
        repeat.period,
        repeat.copies - rows,
        repeat.copies,
        budget,
    )?;
    let first = tail.partition_point(|&(cycle, _)| cycle <= tail_start);
    let count = first.checked_sub(1).map_or(0, |last| tail[last].1);
    steps.push((tail_start, count));
    steps.extend_from_slice(&tail[first..]);
    steps.dedup_by_key(|(_, count)| *count);
    Some(steps)
}

fn copy_steps(
    held: &[(Window<'_>, i64)],
    period: i64,
    first: i64,
    last: i64,
    budget: &mut usize,
) -> Option<Steps> {
    let copies = usize::try_from(last.checked_sub(first)?.checked_add(1)?).ok()?;
    let count = copies.checked_mul(held.len())?;
    *budget = budget.checked_sub(count)?;
    let mut windows = Vec::with_capacity(count);
    for &(pulse, begins) in held {
        for copy in first.max(begins)..=last {
            windows.push(shifted(pulse, period, copy)?);
        }
    }
    local(windows.iter().collect(), budget).ok()
}

fn rolled_cause(
    preview: &TimedDetail,
    played: &[Window<'_>],
    repeats: &[Repeated<'_>],
) -> Option<String> {
    let boundaries = &preview.segments.as_ref()?.boundaries;
    let mut seen = BTreeSet::new();
    for mut id in played
        .iter()
        .map(|pulse| pulse.segment as i64)
        .chain(repeats.iter().map(|repeat| repeat.first - 1))
    {
        while let Some(boundary) = boundaries.get(&id) {
            if !seen.insert(id) {
                break;
            }
            id = boundary.previous;
        }
    }
    let visible: Vec<_> = seen
        .into_iter()
        .filter_map(|id| boundaries.get(&id))
        .filter(|row| row.shift != Some(0))
        .collect();
    let mut more = 0_u128;
    for repeat in repeats {
        let inside = |id| (repeat.first..repeat.end).contains(&id);
        let follows = played.iter().any(|pulse| inside(pulse.segment as i64))
            || boundaries
                .values()
                .any(|boundary| inside(boundary.previous));
        let copies = repeat.copies - i64::from(!follows);
        let per_copy = repeat
            .heads
            .keys()
            .filter(|anchor| boundaries[anchor].shift != Some(0))
            .count();
        more = more.checked_add(copies as u128 * per_copy as u128)?;
    }
    let mut waits: Vec<_> = visible
        .iter()
        .take(3)
        .map(|row| {
            describe_wait(
                &row.kind,
                row.line_or_link,
                row.start,
                row.shift,
                &preview.lines,
            )
        })
        .collect();
    let unseen = more.checked_add(visible.len() as u128)?.saturating_sub(3);
    if unseen != 0 {
        waits.push(format!("{unseen} more such waits"));
    }
    Some(describe_waits(&waits))
}
