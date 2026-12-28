// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
};

use super::{LaneActivity, lane_span};
use crate::{
    Detail, DetailCondition, DetailLine, Error, ErrorKind, Pulse, PulseKind, Segment, Target,
    module::{ControlAttributes, Module, TimedDetail},
};

type Steps = Vec<(i128, i64)>;
type Changes = BTreeMap<i128, i64>;

mod branches;
mod rolled;
pub(crate) use rolled::{RolledSliding, rolled_shared_tone_violation};

const UNSUPPORTED: Error =
    Error::UnsupportedControllerReport("sliding lane timing cannot be resolved");
const BUDGET: Error =
    Error::UnsupportedControllerReport("sliding lane replay exceeds its work budget");
const REPLAY_WORK: usize = 1 << 22;
const LANE_KINDS: [(PulseKind, &str, &str); 2] = [
    (PulseKind::Drive, "drive", "max_concurrent_drives"),
    (PulseKind::Readout, "readout", "max_concurrent_readouts"),
];

#[derive(Debug)]
pub(crate) struct SlidingLaneLimits {
    limits: [Option<i64>; 2],
    control: ControlAttributes,
}

impl SlidingLaneLimits {
    pub(crate) fn for_target(target: &Target) -> Option<Self> {
        let control = target.export_control_system();
        let limits = [
            control["max_concurrent_drives"].as_i64(),
            control["max_concurrent_readouts"].as_i64(),
        ];
        (limits != [None, None]).then(|| Self {
            limits,
            control: target.native_control().clone(),
        })
    }

    pub(crate) fn violations(&self, module: &Module) -> Result<Vec<String>, Error> {
        if module.classical_declarations()?.is_empty() {
            return Ok(Vec::new());
        }
        let preview = module.sliding_preview()?;
        if !preview.sliding_lanes(self.limits.map(|limit| limit.is_some()))
            || LANE_KINDS
                .into_iter()
                .zip(self.limits)
                .any(|((_, name, _), limit)| {
                    limit.is_some()
                        && preview.events.iter().any(|event| {
                            event.kind == name
                                && (event.timing.end.is_none() || event.line.is_none())
                        })
                })
        {
            return Ok(Vec::new());
        }
        if !preview.repeats.is_empty()
            && let Some(violations) = self.rolled_violations(&preview)?
        {
            return Ok(violations);
        }
        let (detail, segments) = module.replay_sliding_lanes(preview)?;
        if detail.pulses.iter().any(|pulse| {
            let constrained = match pulse.kind {
                PulseKind::Drive => self.limits[0].is_some(),
                PulseKind::Readout => self.limits[1].is_some(),
                PulseKind::Probe => false,
            };
            constrained
                && (pulse.start_cycles.is_none()
                    || pulse.duration_cycles.is_none()
                    || (pulse.qudit.is_none() && self.control.has_line_delays()))
        }) {
            return Ok(Vec::new());
        }
        let mut violations = Vec::new();
        for ((kind, name, field), limit) in LANE_KINDS.into_iter().zip(self.limits) {
            if let Some(limit) = limit
                && let Some(found) =
                    first_over(&detail, &segments, &self.control, kind, limit, REPLAY_WORK)?
            {
                let waits = wait_cause(&found, &detail, &segments);
                violations.push(message(&found, &waits, name, field, limit));
            }
        }
        Ok(violations)
    }

    fn rolled_violations(&self, preview: &TimedDetail) -> Result<Option<Vec<String>>, Error> {
        let mut violations = Vec::new();
        for ((kind, name, field), limit) in LANE_KINDS.into_iter().zip(self.limits) {
            let Some(limit) = limit else {
                continue;
            };
            let indices = preview
                .events
                .iter()
                .enumerate()
                .filter_map(|(index, event)| (event.kind == name).then_some(index))
                .collect::<Vec<_>>();
            let counted = rolled::rolled_violation(
                preview,
                &indices,
                limit,
                |index| {
                    let event = &preview.events[index];
                    let line = preview.lines.get(usize::try_from(event.line?).ok()?)?;
                    // Global limits count schedule time before each line's delay.
                    let delay = line.qudit.map_or(0, |qudit| {
                        self.control
                            .line_delay_cycles(kind == PulseKind::Readout, qudit)
                    });
                    Some((
                        event.timing.start?.checked_sub(delay)?,
                        event.timing.end?.checked_sub(delay)?,
                    ))
                },
                |found, waits| message(found, waits, name, field, limit),
            );
            match counted {
                Ok(RolledSliding::Counted(violation)) => violations.extend(violation),
                Ok(RolledSliding::NeedsReplay) => return Ok(None),
                Err(error) if error.kind() == ErrorKind::Unsupported => return Ok(None),
                Err(error) => return Err(error),
            }
        }
        Ok(Some(violations))
    }
}

fn message(found: &LaneWitness, waits: &str, kind: &str, field: &str, limit: i64) -> String {
    let first = found.first;
    let count = found.at_first;
    let more = if found.most > count {
        format!(", and up to {}", found.most)
    } else {
        String::new()
    };
    format!(
        "{count} {kind}s can play at once from cycle {first}{more}: {waits}; the control system plays at most {limit} ({field}): sync the lines after the wait, so that they wait together, or give the wait bounds that keep them apart"
    )
}

fn wait_cause(found: &LaneWitness, detail: &Detail, segments: &[Segment]) -> String {
    let mut waits = Vec::new();
    for id in found.waits.iter().take(3).copied() {
        let segment = &segments[id];
        waits.push(describe_wait(
            &segment.opened_by,
            segment.line_or_link.unwrap_or(-1),
            segment.start_cycles,
            local_range(segment, &segments[segment.previous.unwrap_or(0)]),
            &detail.lines,
        ));
    }
    if found.waits.len() > waits.len() {
        waits.push(format!(
            "{} more such waits",
            found.waits.len() - waits.len()
        ));
    }
    describe_waits(&waits)
}

fn describe_wait(
    kind: &str,
    line: i64,
    start: i64,
    range: Option<i128>,
    lines: &[DetailLine],
) -> String {
    let on = if kind == "answer" {
        format!("the blocking wait on link {line}")
    } else {
        lines
            .get(line as usize)
            .and_then(|line| {
                Some(format!(
                    "the wait on {}{}",
                    line.role.chars().next()?,
                    line.qudit?
                ))
            })
            .unwrap_or_else(|| "the wait".to_owned())
    };
    let later = range.map_or_else(
        || "any number of".to_owned(),
        |range| format!("up to {range}"),
    );
    format!("{on} that ends at cycle {start} ({later} cycles later)")
}

fn describe_waits(waits: &[String]) -> String {
    let waits = waits.join(", ");
    format!(
        "what follows {waits} starts later in a run than it is placed, each wait's length counted as independent of the others'"
    )
}

pub(crate) fn sliding_shared_tone_violation(
    detail: &Detail,
    segments: &[Segment],
    pulses: &[&Pulse],
    label: &str,
    limit: usize,
) -> Result<Option<String>, Error> {
    let Ok(limit) = i64::try_from(limit) else {
        return Ok(None);
    };
    if pulses.len() > REPLAY_WORK {
        return Err(BUDGET);
    }
    // Shared tones use the scheduled times of their handles on one physical line.
    let windows = pulses
        .iter()
        .map(|pulse| {
            let segment = detail
                .event_segment(pulse.index)
                .and_then(|segment| usize::try_from(segment).ok())
                .ok_or(UNSUPPORTED)?;
            let start = pulse.start_cycles.ok_or(UNSUPPORTED)?;
            let end = start
                .checked_add(pulse.duration_cycles.ok_or(UNSUPPORTED)?)
                .ok_or(UNSUPPORTED)?;
            Ok(Window {
                segment,
                start,
                end,
                conditions: &pulse.conditions,
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    Ok(sweep(&windows, segments, limit, REPLAY_WORK)?
        .map(|found| shared_message(&found, label, limit, &wait_cause(&found, detail, segments))))
}

fn shared_message(found: &LaneWitness, label: &str, limit: i64, waits: &str) -> String {
    let first = found.first;
    let count = found.at_first;
    let more = if found.most > count {
        format!(", and up to {}", found.most)
    } else {
        String::new()
    };
    format!(
        "{label} can play {count} tones at once from cycle {first}{more}: {waits}; it plays at most {limit} (max_concurrent_tones): sync the lines after the wait, so that they wait together, give the wait bounds that keep them apart, or raise its max_concurrent_tones"
    )
}

#[derive(Debug, Eq, PartialEq)]
pub(super) struct LaneWitness {
    pub first: i64,
    pub at_first: i64,
    pub most: i64,
    pub waits: Vec<usize>,
}

#[derive(Clone, Copy)]
struct Window<'a> {
    segment: usize,
    start: i64,
    end: i64,
    conditions: &'a [DetailCondition],
}

struct Slide {
    home: usize,
    parent: Option<usize>,
    range: Option<i128>,
}

/// Evaluate an already bounded, fully unrolled native controller detail.
/// Event and boundary segment IDs must belong to the same placed module.
pub(super) fn first_over(
    detail: &Detail,
    segments: &[Segment],
    control: &ControlAttributes,
    kind: PulseKind,
    limit: i64,
    budget: usize,
) -> Result<Option<LaneWitness>, Error> {
    let role = match kind {
        PulseKind::Drive => 0,
        PulseKind::Readout => 1,
        PulseKind::Probe => return Err(UNSUPPORTED),
    };
    if detail.pulses.len() > budget {
        return Err(BUDGET);
    }
    let windows = detail
        .pulses
        .iter()
        .filter(|pulse| pulse.kind == kind)
        .map(|pulse| {
            let segment = detail
                .event_segment(pulse.index)
                .and_then(|segment| usize::try_from(segment).ok())
                .ok_or(UNSUPPORTED)?;
            let (start, end) = lane_span(
                pulse.start_cycles,
                pulse.duration_cycles,
                pulse
                    .qudit
                    .or_else(|| (!control.has_line_delays()).then_some(0)),
                role,
                control,
            )?;
            Ok(Window {
                segment,
                start,
                end,
                conditions: &pulse.conditions,
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    sweep(&windows, segments, limit, budget)
}

fn spend(budget: &mut usize, used: usize) -> Result<(), Error> {
    *budget = budget.checked_sub(used).ok_or(BUDGET)?;
    Ok(())
}

fn local_range(segment: &Segment, parent: &Segment) -> Option<i128> {
    segment
        .max_shift_cycles
        .zip(parent.max_shift_cycles)
        .map(|(upper, lower)| i128::from(upper) - i128::from(lower))
}

fn topology(segments: &[Segment]) -> Result<Vec<Slide>, Error> {
    let mut slides = vec![Slide {
        home: 0,
        parent: None,
        range: Some(0),
    }];
    for (index, segment) in segments.iter().enumerate().skip(1) {
        let parent = segment
            .previous
            .filter(|&parent| parent < index)
            .ok_or(UNSUPPORTED)?;
        let range = local_range(segment, &segments[parent]);
        if range.is_some_and(|range| range < 0) {
            return Err(UNSUPPORTED);
        }
        let parent = slides[parent].home;
        // Fixed shifts count with the parent so its branch arms are shared.
        let home = if range == Some(0) { parent } else { index };
        slides.push(Slide {
            home,
            parent: Some(parent),
            range,
        });
    }
    Ok(slides)
}

fn sweep(
    windows: &[Window<'_>],
    segments: &[Segment],
    limit: i64,
    budget: usize,
) -> Result<Option<LaneWitness>, Error> {
    if segments.is_empty() {
        return Err(UNSUPPORTED);
    }
    sweep_projected(windows, topology(segments)?, BTreeMap::new(), limit, budget)
}

fn sweep_projected(
    windows: &[Window<'_>],
    mut slides: Vec<Slide>,
    mut counted: BTreeMap<usize, Steps>,
    limit: i64,
    mut budget: usize,
) -> Result<Option<LaneWitness>, Error> {
    spend(&mut budget, slides.len())?;
    spend(&mut budget, windows.len())?;
    let mut by_segment: BTreeMap<usize, Vec<_>> = BTreeMap::new();
    for window in windows {
        let slide = slides.get(window.segment).ok_or(UNSUPPORTED)?;
        if window.start < window.end {
            by_segment.entry(slide.home).or_default().push(window);
        }
    }
    let waits = merge_chains(&mut slides, &mut by_segment, &counted);
    let mut remaining: BTreeSet<_> = by_segment.keys().chain(counted.keys()).copied().collect();
    let mut descendant = BTreeMap::<usize, Changes>::new();
    while let Some(segment) = remaining.pop_last() {
        let mut changes = descendant.remove(&segment).unwrap_or_default();
        if let Some(pulses) = by_segment.remove(&segment) {
            add(&mut changes, local(pulses, &mut budget)?);
        }
        if let Some(steps) = counted.remove(&segment) {
            add(&mut changes, steps);
        }
        spend(&mut budget, changes.len())?;
        let steps = sum(changes);
        let slide = &slides[segment];
        let Some(parent) = slide.parent else {
            let Some(&(cycle, at_first)) = steps.iter().find(|&&(_, count)| count > limit) else {
                return Ok(None);
            };
            let first = i64::try_from(cycle).map_err(|_| UNSUPPORTED)?;
            let most = steps
                .iter()
                .map(|&(_, count)| count)
                .max()
                .unwrap_or(at_first);
            return Ok(Some(LaneWitness {
                first,
                at_first,
                most,
                waits,
            }));
        };
        if !steps.is_empty() {
            remaining.insert(parent);
            spend(&mut budget, steps.len().saturating_mul(2))?;
            add(
                descendant.entry(parent).or_default(),
                delayed(steps, slide.range),
            );
        }
    }
    Ok(None)
}

fn add_shift(first: Option<i128>, second: Option<i128>) -> Option<i128> {
    first.zip(second).map(|(first, second)| first + second)
}

fn merge_chains<'a>(
    slides: &mut [Slide],
    local: &mut BTreeMap<usize, Vec<&Window<'a>>>,
    kept: &BTreeMap<usize, Steps>,
) -> Vec<usize> {
    let mut needed = BTreeSet::new();
    for &segment in local.keys().chain(kept.keys()) {
        let mut current = Some(segment);
        while let Some(at) = current {
            if !needed.insert(at) {
                break;
            }
            current = slides[at].parent;
        }
    }
    let waits = needed
        .iter()
        .copied()
        .filter(|&id| slides[id].range != Some(0))
        .collect();
    let mut following: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &segment in &needed {
        if let Some(parent) = slides[segment].parent {
            following.entry(parent).or_default().push(segment);
        }
    }
    // Match the reference full check's compression of non-overlapping
    // consecutive waits on a single timeline before evaluating the steps.
    for head in needed.clone() {
        if !needed.contains(&head) {
            continue;
        }
        let Some(&[first]) = following.get(&head).map(Vec::as_slice) else {
            continue;
        };
        if kept.contains_key(&first) {
            continue;
        }
        let mut last = first;
        let mut block = local.remove(&first).unwrap_or_default();
        let mut end = block.iter().map(|window| window.end).max();
        let mut total = slides[first].range;
        let mut within = Some(0);
        while let Some(&[next]) = following.get(&last).map(Vec::as_slice) {
            if kept.contains_key(&next) {
                break;
            }
            if let Some(windows) = local.get(&next) {
                let start = windows.iter().map(|window| window.start).min();
                if end.zip(start).is_some_and(|(end, start)| start < end) {
                    break;
                }
                end = windows.iter().map(|window| window.end).max().or(end);
                block.extend(local.remove(&next).unwrap_or_default());
            }
            total = add_shift(total, slides[next].range);
            within = add_shift(within, slides[next].range);
            following.remove(&last);
            needed.remove(&next);
            last = next;
        }
        if !block.is_empty() {
            local.insert(first, block);
        }
        if last != first {
            slides[first].range = total;
            if let Some(tail) = following.remove(&last) {
                for &child in &tail {
                    slides[child].parent = Some(first);
                    slides[child].range = add_shift(slides[child].range, within);
                }
                following.insert(first, tail);
            }
        }
    }
    waits
}

fn record(steps: &mut Steps, cycle: i128, count: i64) {
    if steps.last().map_or(0, |&(_, count)| count) != count {
        steps.push((cycle, count));
    }
}

fn local(pulses: Vec<&Window<'_>>, budget: &mut usize) -> Result<Steps, Error> {
    if !branches::forms_tree(&pulses) {
        return branches::count(&pulses, budget);
    }
    let mut edges = Vec::with_capacity(2 * pulses.len());
    for pulse in pulses {
        edges.push((pulse.start, 1, pulse.conditions));
        edges.push((pulse.end, -1, pulse.conditions));
    }
    edges.sort_unstable_by_key(|&(cycle, difference, _)| (cycle, difference));
    let mut active = LaneActivity::default();
    let mut steps = Vec::new();
    for at_cycle in edges.chunk_by(|a, b| a.0 == b.0) {
        for &(_, difference, conditions) in at_cycle {
            active.change(conditions, difference);
        }
        record(&mut steps, i128::from(at_cycle[0].0), active.simultaneous);
    }
    Ok(steps)
}

fn add(changes: &mut Changes, steps: Steps) {
    let mut previous = 0;
    for (cycle, count) in steps {
        *changes.entry(cycle).or_default() += count - previous;
        previous = count;
    }
}

fn sum(changes: Changes) -> Steps {
    let mut steps = Vec::new();
    let mut count = 0;
    for (cycle, difference) in changes {
        count += difference;
        record(&mut steps, cycle, count);
    }
    steps
}

fn delayed(steps: Steps, range: Option<i128>) -> Steps {
    let mut delayed = Vec::new();
    let Some(range) = range else {
        let mut peak = 0;
        for (cycle, count) in steps {
            if count > peak {
                peak = count;
                delayed.push((cycle, count));
            }
        }
        return delayed;
    };
    // The maximum count of the child at time t-d, for each 0 <= d <= range.
    // Delay widens a step to the right. A heap selects the highest live step.
    let mut cycles = BTreeSet::new();
    let mut spans = Vec::new();
    for (index, &(start, count)) in steps.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let end = steps
            .get(index + 1)
            .map_or(i128::MAX, |&(next, _)| next + range);
        spans.push((start, end, count));
        cycles.insert(start);
        if end != i128::MAX {
            cycles.insert(end);
        }
    }
    let mut spans = spans.into_iter().peekable();
    let mut active = BinaryHeap::new();
    for cycle in cycles {
        while spans.peek().is_some_and(|&(start, _, _)| start <= cycle) {
            let (_, end, count) = spans.next().unwrap();
            active.push((count, Reverse(end)));
        }
        while active.peek().is_some_and(|&(_, Reverse(end))| end <= cycle) {
            active.pop();
        }
        record(
            &mut delayed,
            cycle,
            active.peek().map_or(0, |&(count, _)| count),
        );
    }
    delayed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LoadOptions, LoadValue, compiler::load, system::QuantumSystem};

    #[test]
    fn sliding_windows_match_python_for_non_nested_branch_paths() {
        let condition = |branch, arm| DetailCondition {
            branch,
            arm,
            test: "test".into(),
            readouts: vec![],
            answers: vec![],
            result: None,
            expression: None,
            measurements: None,
        };
        let first = [condition(1, true), condition(7, true)];
        let second = [condition(2, true), condition(7, false)];
        let other = [condition(9, true)];
        let windows = [
            Window {
                start: 0,
                end: 20,
                segment: 0,
                conditions: &first,
            },
            Window {
                start: 10,
                end: 30,
                segment: 0,
                conditions: &second,
            },
            Window {
                start: 15,
                end: 25,
                segment: 0,
                conditions: &other,
            },
        ];
        let mut budget = REPLAY_WORK;
        let steps = local(windows.iter().collect(), &mut budget).unwrap();
        assert_eq!(steps, [(0, 1), (15, 2), (25, 1), (30, 0)]);
        assert_eq!(local(windows.iter().collect(), &mut 0), Err(BUDGET));
    }

    #[test]
    fn the_native_replay_uses_the_same_witness_as_python() {
        check_native_replay(196, 313);
    }

    #[test]
    fn a_trip_spanning_too_many_periods_replays_exactly() {
        check_native_replay(8000, 8000);
    }

    fn check_native_replay(second_drive_start: i64, first_violation: i64) {
        let timed = include_str!("../../../../../tests/parity/fixtures/sliding_order_timed.mlir")
            .replace(
                "start_cycles = 196 : i64",
                &format!("start_cycles = {second_drive_start} : i64"),
            );
        let mut system: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../tests/parity/fixtures/sliding_order_system.json"
        ))
        .unwrap();
        let target = QuantumSystem::from_dict(&system).unwrap().target().unwrap();
        let options = LoadOptions {
            values: &[("tau0", LoadValue::Float(10.0))],
            link_ids: &[(0, 0)],
            ..LoadOptions::new("main", target.clock_ghz(), 3)
        };
        let program = load(timed.as_bytes(), &target, &[0, 1, 2], &options).unwrap();
        let preview = program.module.sliding_preview().unwrap();
        assert!(preview.sliding_lanes([true, false]));
        assert!(
            SlidingLaneLimits::for_target(&target)
                .unwrap()
                .rolled_violations(&preview)
                .unwrap()
                .is_none()
        );
        assert!(program.module.has_sliding_lane_timing().unwrap());
        assert!(
            crate::controller::check(&program, None)
                .unwrap()
                .violations
                .is_empty()
        );
        let summary = program.summary().unwrap();
        assert!(!summary.exact);
        assert_eq!(summary.drive.peak, None);
        let (detail, segments) = program.module.bounded_timing_replay().unwrap();
        assert_eq!(segments.len(), 101);
        let check = |limit| {
            first_over(
                &detail,
                &segments,
                target.native_control(),
                PulseKind::Drive,
                limit,
                1 << 22,
            )
            .unwrap()
        };
        let found = check(2).unwrap();
        assert_eq!(
            (found.first, found.at_first, found.most),
            (first_violation, 3, 3)
        );
        assert_eq!(check(3), None);

        system["control_system"]["max_concurrent_drives"] = 2.into();
        let target = QuantumSystem::from_dict(&system).unwrap().target().unwrap();
        let refused = load(timed.as_bytes(), &target, &[0, 1, 2], &options).unwrap_err();
        assert_eq!(refused.kind(), crate::ErrorKind::ControllerLimit);
        let diagnostic = refused.to_string();
        assert!(
            diagnostic.contains(&format!(
                "3 drives can play at once from cycle {first_violation}:"
            )),
            "{diagnostic}"
        );
        assert!(diagnostic.contains("97 more such waits"), "{diagnostic}");
    }

    #[test]
    fn the_order_error_replay_finds_three_drives_at_cycle_313() {
        #[derive(serde::Deserialize)]
        struct Fixture {
            segments: Vec<(Option<usize>, i64, Option<i64>)>,
            drives: Vec<(usize, i64, i64)>,
        }

        let data: Fixture = serde_json::from_str(include_str!(
            "../../../../../tests/parity/fixtures/sliding_order_full_walk.json"
        ))
        .unwrap();
        let segments: Vec<_> = data
            .segments
            .into_iter()
            .enumerate()
            .map(
                |(index, (previous, start_cycles, max_shift_cycles))| Segment {
                    index,
                    opened_by: if index == 0 { "start" } else { "wait" }.to_owned(),
                    line_or_link: (index != 0).then_some(0),
                    start_cycles,
                    min_shift_cycles: 0,
                    max_shift_cycles,
                    previous,
                },
            )
            .collect();
        let windows: Vec<_> = data
            .drives
            .into_iter()
            .map(|(segment, start, end)| Window {
                segment,
                start,
                end,
                conditions: &[],
            })
            .collect();
        let found = sweep(&windows, &segments, 2, 1 << 22).unwrap().unwrap();
        assert_eq!((found.first, found.at_first, found.most), (313, 3, 3));
        assert_eq!(found.waits.len(), 100);
        assert_eq!(sweep(&windows, &segments, 3, 1 << 22).unwrap(), None);
        assert!(sweep(&windows, &segments, 2, 100).is_err());
    }

    #[test]
    fn unbounded_and_nested_delays_use_the_running_maximum() {
        assert_eq!(
            delayed(vec![(20, 1), (21, 2), (22, 1), (24, 0)], None),
            [(20, 1), (21, 2)]
        );
        assert_eq!(
            delayed(vec![(20, 1), (21, 2), (22, 1), (24, 0)], Some(2)),
            [(20, 1), (21, 2), (24, 1), (26, 0)]
        );
    }

    #[test]
    fn fixed_boundaries_share_branch_choices() {
        let root = Segment {
            index: 0,
            opened_by: "start".to_owned(),
            line_or_link: None,
            start_cycles: 0,
            min_shift_cycles: 0,
            max_shift_cycles: Some(0),
            previous: None,
        };
        let fixed = Segment {
            index: 1,
            previous: Some(0),
            ..root.clone()
        };
        let then_arm = DetailCondition {
            branch: 0,
            arm: true,
            test: "expression".to_owned(),
            readouts: Vec::new(),
            answers: Vec::new(),
            result: None,
            expression: None,
            measurements: None,
        };
        let else_arm = DetailCondition {
            arm: false,
            ..then_arm.clone()
        };
        let windows = [
            Window {
                segment: 0,
                start: 2,
                end: 6,
                conditions: std::slice::from_ref(&then_arm),
            },
            Window {
                segment: 1,
                start: 2,
                end: 6,
                conditions: std::slice::from_ref(&else_arm),
            },
        ];
        assert_eq!(sweep(&windows, &[root, fixed], 1, 32).unwrap(), None);
    }
}
