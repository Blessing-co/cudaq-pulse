// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use super::{
    Error, Fill, IdleBoundary, IdleOutcome, IdleReplacement, IdleReplacementError, IdleResult,
    IdleWindow, IdleWindowStatus, Scheduled, SiteKind, SiteLineRole, SiteTree, Target,
    fixed_idle_intervals, record,
};
use crate::Site;

mod source;

pub(super) const UNCOMPARED_WINDOW: &str = "left alone: with it filled the schedule lists the rounds of the kernel's loops in loops of another shape, and whether an operation moved was not checked: the kernel's operations run more than 65536 times, the most that are compared one by one";

#[derive(Clone, Copy)]
struct Origin {
    site: usize,
    loop_site: Option<usize>,
    iteration: i64,
}

struct LoopBounds {
    trips: i64,
    stride: i64,
    start: i64,
    end: i64,
    first_steady_round: i64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PlacementScope {
    OutsideLoop,
    FirstRound {
        loop_site: usize,
    },
    Repeated {
        loop_site: usize,
        first_round: i64,
        rounds: usize,
        across_rounds: bool,
    },
    AfterLoop {
        loop_site: usize,
    },
}

impl PlacementScope {
    fn rounds(self) -> usize {
        match self {
            Self::Repeated { rounds, .. } => rounds,
            _ => 1,
        }
    }

    fn is_whole_loop(self) -> bool {
        matches!(
            self,
            Self::Repeated {
                first_round: 0,
                across_rounds: false,
                ..
            }
        )
    }
}

type GapIdentity = (i64, usize, usize, usize, i64);

#[derive(Default)]
struct SampledGaps {
    // The same boundary sites can name both an exceptional first round and
    // a steady gap. Only steady gaps are deduplicated here.
    repeated: BTreeMap<GapIdentity, (i64, i64)>,
}

impl SampledGaps {
    fn scope(
        &mut self,
        sample: &Sample,
        interval: crate::exposure::IdleInterval,
        left: Option<Origin>,
        right: Option<Origin>,
    ) -> IdleResult<Option<PlacementScope>> {
        let Some((left, loop_site)) = left.and_then(|origin| Some((origin, origin.loop_site?)))
        else {
            return Ok(Some(PlacementScope::OutsideLoop));
        };
        let bounds = &sample.loops[&loop_site];
        let Some(right) = right.filter(|origin| origin.loop_site == Some(loop_site)) else {
            return if left.iteration == bounds.trips - 1 {
                Ok(Some(PlacementScope::AfterLoop { loop_site }))
            } else {
                Err(unsupported())
            };
        };
        let distance = right.iteration - left.iteration;
        if distance > 1 {
            // The middle rounds are absent from the sample, not idle.
            return Ok(None);
        }
        if distance < 0 {
            return Err(unsupported());
        }
        if left.iteration < bounds.first_steady_round {
            return Ok(Some(PlacementScope::FirstRound { loop_site }));
        }

        let key = (interval.qudit, loop_site, left.site, right.site, distance);
        let span = (interval.start_cycles, interval.end_cycles);
        if let Some(&(start, end)) = self.repeated.get(&key) {
            let displacement = (left.iteration - bounds.first_steady_round)
                .checked_mul(bounds.stride)
                .ok_or_else(unsupported)?;
            if start.checked_add(displacement) != Some(span.0)
                || end.checked_add(displacement) != Some(span.1)
            {
                return Err(unsupported());
            }
            return Ok(None);
        }
        if left.iteration != bounds.first_steady_round {
            return Err(unsupported());
        }
        self.repeated.insert(key, span);
        let rounds = usize::try_from(bounds.trips - bounds.first_steady_round - distance)
            .map_err(|_| unsupported())?;
        Ok(Some(PlacementScope::Repeated {
            loop_site,
            first_round: bounds.first_steady_round,
            rounds,
            across_rounds: distance == 1,
        }))
    }
}

struct Sample {
    tree: SiteTree,
    origins: Vec<Origin>,
    loops: BTreeMap<usize, LoopBounds>,
    line_ends: Vec<i64>,
}

fn unsupported() -> IdleReplacementError {
    Error::InvalidSimulationInput(
        "idle reporting requires non-overlapping fixed loops with stable line timing".into(),
    )
    .into()
}

impl Sample {
    fn new(tree: &SiteTree, selected: impl Fn(i64) -> bool) -> IdleResult<Self> {
        let mut sample = Self {
            tree: SiteTree {
                lines: tree.lines.clone(),
                sites: Vec::new(),
            },
            origins: Vec::new(),
            loops: BTreeMap::new(),
            line_ends: vec![0; tree.lines.len()],
        };
        let mut cursor = 0;
        while let Some(site) = tree.sites.get(cursor) {
            if let SiteKind::Loop { trips, body } = &site.kind {
                if *trips > 0 {
                    sample.loop_body(tree, cursor, body.clone(), *trips)?;
                }
            } else {
                sample.append(site, cursor, None, 0, 0)?;
            }
            cursor = site.subtree_end;
        }
        for (site, origin) in sample.tree.sites.iter().zip(&sample.origins) {
            let start = site.start_cycles.ok_or_else(unsupported)?;
            let end = end_of(site)?;
            if sample.loops.iter().any(|(&index, bounds)| {
                origin.loop_site != Some(index) && start < bounds.end && end > bounds.start
            }) {
                // An operation entirely on excluded carriers cannot split a
                // selected carrier's gap. Keep its time in the sample for
                // any later synchronization that uses the line.
                let relevant_line = |index: usize| {
                    let line = sample.tree.lines[index];
                    !matches!(line.role, SiteLineRole::Drive | SiteLineRole::Readout)
                        || line.carrier.is_none_or(&selected)
                };
                if !matches!(site.kind, SiteKind::Timed)
                    || site.line.is_none_or(relevant_line)
                    || site.tone.is_some_and(relevant_line)
                {
                    return Err(unsupported());
                }
            }
        }
        Ok(sample)
    }

    fn append(
        &mut self,
        original: &Site,
        site: usize,
        loop_site: Option<usize>,
        iteration: i64,
        displacement: i64,
    ) -> IdleResult<()> {
        let mut operation = original.clone();
        match &operation.kind {
            SiteKind::Timed
                if matches!(
                    operation.operation.as_str(),
                    "drive" | "readout" | "probe" | "wait"
                ) && !operation.variable =>
            {
                let start = operation
                    .start_cycles
                    .and_then(|start| start.checked_add(displacement))
                    .ok_or_else(unsupported)?;
                operation.start_cycles = Some(start);
                if let Some(line) = operation.line {
                    self.line_ends[line] = self.line_ends[line].max(end_of(&operation)?);
                }
            }
            SiteKind::Sync(lines) => {
                let at = lines
                    .iter()
                    .flatten()
                    .map(|&line| self.line_ends[line])
                    .max()
                    .unwrap_or(0);
                for &line in lines.iter().flatten() {
                    self.line_ends[line] = at;
                }
                operation.start_cycles = Some(at);
                operation.duration_cycles = Some(0);
            }
            _ => return Err(unsupported()),
        }

        operation.shifts.clear();
        operation.subtree_end = self.tree.sites.len() + 1;
        self.tree.sites.push(operation);
        self.origins.push(Origin {
            site,
            loop_site,
            iteration,
        });
        Ok(())
    }

    fn loop_body(
        &mut self,
        tree: &SiteTree,
        index: usize,
        body: std::ops::Range<usize>,
        trips: i64,
    ) -> IdleResult<()> {
        let sites = &tree.sites[body.clone()];
        let mut strides = sites
            .iter()
            .filter(|site| matches!(site.kind, SiteKind::Timed))
            .map(|site| site.shifts.first().copied().flatten());
        let stride = if trips == 1 {
            0
        } else {
            let stride = strides
                .next()
                .flatten()
                .filter(|&stride| stride > 0)
                .ok_or_else(unsupported)?;
            if strides.any(|found| found != Some(stride)) {
                return Err(unsupported());
            }
            stride
        };

        // Two adjacent rounds give both sides of a repeated gap. Keep the
        // last round too, for the actual boundary after the loop.
        let first = self.tree.sites.len();
        let initial_ends = self.line_ends.clone();
        self.append_round(tree, index, body.clone(), 0, stride)?;
        let first_ends = self.line_ends.clone();
        let mut first_steady_round = 0;
        if trips > 1 {
            self.append_round(tree, index, body.clone(), 1, stride)?;
            if !self.starts_shifted(first, sites.len(), stride) {
                first_steady_round = 1;
            }
        }

        if trips > 2 && first_steady_round == 1 {
            self.sample_steady_suffix(tree, index, body, trips, stride)?;
        } else if trips > 2 {
            let skip = (trips - 3).checked_mul(stride).ok_or_else(unsupported)?;
            for (line, end) in self.line_ends.iter_mut().enumerate() {
                if end.checked_sub(first_ends[line]) == Some(stride) {
                    *end = end.checked_add(skip).ok_or_else(unsupported)?;
                } else if *end != initial_ends[line] {
                    return Err(unsupported());
                }
            }
            self.append_round(tree, index, body, trips - 1, stride)?;
        }

        let start = self.tree.sites[first..]
            .iter()
            .filter_map(|site| site.start_cycles)
            .min()
            .ok_or_else(unsupported)?;
        let end = self.tree.sites[first..]
            .iter()
            .try_fold(start, |end, site| {
                Ok::<_, IdleReplacementError>(end.max(end_of(site)?))
            })?;
        self.loops.insert(
            index,
            LoopBounds {
                trips,
                stride,
                start,
                end,
                first_steady_round,
            },
        );
        Ok(())
    }

    fn append_round(
        &mut self,
        tree: &SiteTree,
        index: usize,
        body: std::ops::Range<usize>,
        iteration: i64,
        stride: i64,
    ) -> IdleResult<()> {
        let displacement = iteration.checked_mul(stride).ok_or_else(unsupported)?;
        for site in body {
            self.append(
                &tree.sites[site],
                site,
                Some(index),
                iteration,
                displacement,
            )?;
        }
        Ok(())
    }

    fn starts_shifted(&self, first: usize, count: usize, stride: i64) -> bool {
        let (before, after) = self.tree.sites[first..first + 2 * count].split_at(count);
        before.iter().zip(after).all(|(old, new)| {
            old.start_cycles.and_then(|start| start.checked_add(stride)) == new.start_cycles
        })
    }

    fn sample_steady_suffix(
        &mut self,
        tree: &SiteTree,
        index: usize,
        body: std::ops::Range<usize>,
        trips: i64,
        stride: i64,
    ) -> IdleResult<()> {
        let second = self.tree.sites.len() - body.len();
        let before = self.line_ends.clone();
        self.append_round(tree, index, body.clone(), 2, stride)?;
        if !self.starts_shifted(second, body.len(), stride) {
            return Err(unsupported());
        }

        // Fixed timed sites translate by the stride and each sync is a max of
        // the ends on its input lines. Once all touched line ends translate by
        // the stride, the same transition repeats in each later round.
        let mut touched = vec![false; before.len()];
        for site in &tree.sites[body.clone()] {
            if let SiteKind::Sync(lines) = &site.kind {
                for &line in lines.iter().flatten() {
                    touched[line] = true;
                }
            } else if let Some(line) = site.line {
                touched[line] = true;
            }
        }
        let skip = (trips - 4)
            .max(0)
            .checked_mul(stride)
            .ok_or_else(unsupported)?;
        for ((end, before), touched) in self.line_ends.iter_mut().zip(before).zip(touched) {
            if touched {
                if before.checked_add(stride) != Some(*end) {
                    return Err(unsupported());
                }
                *end = end.checked_add(skip).ok_or_else(unsupported)?;
            } else if *end != before {
                return Err(unsupported());
            }
        }
        if trips > 3 {
            self.append_round(tree, index, body, trips - 1, stride)?;
        }
        Ok(())
    }
}

fn end_of(site: &Site) -> IdleResult<i64> {
    site.start_cycles
        .zip(site.duration_cycles)
        .and_then(|(start, duration)| start.checked_add(duration))
        .ok_or_else(unsupported)
}

type Boundaries = BTreeMap<(i64, i64), usize>;

fn boundaries(sample: &SiteTree) -> IdleResult<(Boundaries, Boundaries)> {
    let mut starts = super::idle_operation_starts(sample);
    let mut ends = BTreeMap::new();
    for (&(carrier, _), &index) in &starts {
        ends.entry((carrier, end_of(&sample.sites[index])?))
            .or_insert(index);
    }
    // A synchronization cuts the idle span at the instant the lines meet.
    // An interval ending there ends at the first sync. An interval beginning
    // there starts after the last sync.
    let mut sync_starts = BTreeMap::new();
    for (index, site) in sample.sites.iter().enumerate() {
        let SiteKind::Sync(lines) = &site.kind else {
            continue;
        };
        let cycle = site.start_cycles.ok_or_else(unsupported)?;
        for &line in lines.iter().flatten() {
            let spec = sample.lines[line];
            if let Some(carrier) = spec.carrier.filter(|_| spec.role == SiteLineRole::Drive) {
                sync_starts.entry((carrier, cycle)).or_insert(index);
                ends.insert((carrier, cycle), index);
            }
        }
    }
    starts.extend(sync_starts);
    Ok((starts, ends))
}

pub(super) fn replace<'a>(
    scheduled: &Scheduled,
    target: &Target,
    original: &SiteTree,
    duration: i64,
    threshold: i64,
    rule_for: impl Fn(i64) -> Option<&'a IdleReplacement<'a>>,
) -> IdleResult<IdleOutcome> {
    let sample = Sample::new(original, |qudit| rule_for(qudit).is_some())?;
    // The timed insertion assumes each drive line can retain its own lane.
    // With shared lanes or a switch penalty, schedule a candidate from source.
    let drive_lines = original
        .lines
        .iter()
        .filter(|line| line.role == SiteLineRole::Drive);
    let enough_lanes = usize::try_from(scheduled.schedule.max_drives)
        .is_ok_and(|lanes| lanes >= drive_lines.clone().count());
    let lanes_allow_fill = !matches!(scheduled.schedule.policy, "rcp" | "alap_rcp")
        || (enough_lanes && scheduled.schedule.switch_penalty == 0);
    let needs_loop_placement = sample
        .loops
        .values()
        .any(|bounds| bounds.first_steady_round != 0);
    let needs_lane_placement = !lanes_allow_fill
        && scheduled.prepared_idle_source().is_some()
        && drive_lines
            .filter_map(|line| line.carrier)
            .any(|qudit| rule_for(qudit).is_some_and(|rule| rule.fill.is_some()));
    if needs_loop_placement || needs_lane_placement {
        return source::replace(
            scheduled, target, original, &sample, duration, threshold, rule_for,
        );
    }
    let (starts, ends) = boundaries(&sample.tree)?;
    let syncs = super::line_syncs(&sample.tree, SiteLineRole::Drive)?;
    let mut windows = Vec::new();
    let mut recorded = Vec::new();
    let mut grouped = SampledGaps::default();
    for gap in fixed_idle_intervals(&sample.tree, threshold, None, true)? {
        let Some(rule) = rule_for(gap.qudit) else {
            continue;
        };
        let cuts = syncs.get(&gap.qudit).into_iter().flat_map(|timed| {
            timed.range((
                std::ops::Bound::Excluded(gap.start_cycles),
                std::ops::Bound::Excluded(gap.end_cycles),
            ))
        });
        let mut start = gap.start_cycles;
        for end in cuts
            .map(|(&cycle, _)| cycle)
            .chain(std::iter::once(gap.end_cycles))
        {
            let interval = crate::exposure::IdleInterval {
                qudit: gap.qudit,
                start_cycles: start,
                end_cycles: end,
            };
            start = end;
            let length = end - interval.start_cycles;
            if length < rule.threshold_cycles {
                continue;
            }
            let left = ends
                .get(&(gap.qudit, interval.start_cycles))
                .map(|&index| sample.origins[index]);
            let right = starts
                .get(&(gap.qudit, end))
                .map(|&index| sample.origins[index]);
            let Some(scope) = grouped.scope(&sample, interval, left, right)? else {
                continue;
            };
            let rounds = scope.rounds();
            let before: Option<IdleBoundary> =
                right.map(|origin| scheduled.idle_boundary(&original.sites[origin.site]));
            let status = if rounds == 1 && gap.start_cycles == 0 && !rule.leading {
                IdleWindowStatus::Leading
            } else if rounds == 1 && gap.end_cycles == duration && !rule.trailing {
                IdleWindowStatus::Trailing
            } else {
                IdleWindowStatus::NoFill
            };
            let mut window = IdleWindow {
                interval,
                status,
                fill_start_cycles: None,
                colour: None,
                before,
                fill_name: None,
                rounds,
                refusal: None,
            };
            if status == IdleWindowStatus::NoFill
                && let Some(fill) = rule.fill
            {
                if !scope.is_whole_loop() {
                    return Err(IdleReplacementError::InvalidFill(
                        "a retained idle fill needs a same-round window",
                    ));
                }
                if let Some(fill) = record(
                    target,
                    &mut window,
                    rule.align,
                    Fill::Ordinary(fill),
                    None,
                    false,
                )? {
                    if !lanes_allow_fill {
                        return Err(IdleReplacementError::InvalidFill(
                            "retained idle fills under resource-constrained scheduling need a drive \
                             lane for each line and no line switch penalty",
                        ));
                    }
                    if fill.readout || fill.coupling_pair.is_some() || !fill.other_qudits.is_empty()
                    {
                        return Err(IdleReplacementError::InvalidFill(
                            "a retained idle fill needs fixed drives and waits on its own line",
                        ));
                    }
                    window.status = IdleWindowStatus::Filled;
                    window.fill_start_cycles = Some(fill.start_cycles);
                    recorded.push(fill);
                }
            }
            windows.push(window);
        }
    }
    let fills = recorded.iter().collect::<Vec<_>>();
    let schedule = scheduled.place_idle_fills(target, original, duration, &fills, false, true)?;
    Ok(IdleOutcome { schedule, windows })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Module, ReadOptions, SiteLine, module::FlatIdleFill};

    fn site(operation: &str, kind: SiteKind) -> Site {
        Site {
            kind,
            operation: operation.to_owned(),
            number: None,
            line: None,
            tone: None,
            start_cycles: None,
            duration_cycles: None,
            shifts: Vec::new(),
            variable: false,
            subtree_end: 0,
        }
    }

    fn sync(lines: &[usize]) -> Site {
        site(
            "sync",
            SiteKind::Sync(lines.iter().copied().map(Some).collect()),
        )
    }

    fn wait(line: usize, start: i64, length: i64, stride: i64) -> Site {
        let mut site = site("wait", SiteKind::Timed);
        site.line = Some(line);
        site.start_cycles = Some(start);
        site.duration_cycles = Some(length);
        site.shifts.push(Some(stride));
        site
    }

    fn retained(trips: i64, lines: usize, body: Vec<Site>) -> SiteTree {
        let end = body.len() + 1;
        let mut root = site(
            "for",
            SiteKind::Loop {
                trips,
                body: 1..end,
            },
        );
        root.subtree_end = end;
        SiteTree {
            lines: (0..lines)
                .map(|index| SiteLine {
                    role: if index < 3 {
                        SiteLineRole::Drive
                    } else {
                        SiteLineRole::Readout
                    },
                    carrier: Some((index % 3) as i64),
                })
                .collect(),
            sites: std::iter::once(root)
                .chain(body.into_iter().enumerate().map(|(index, mut site)| {
                    site.subtree_end = index + 2;
                    site
                }))
                .collect(),
        }
    }

    #[test]
    fn a_delayed_first_sync_settles_without_walking_the_retained_loop() {
        // Python's natural 96,000-site idle fallback has this compact body.
        let mut body = vec![
            sync(&[3, 0, 1, 5, 4]),
            sync(&[4, 1, 2, 3]),
            sync(&[4, 1, 2, 3]),
            wait(4, 0, 1_000, 12_000),
        ];
        body.extend((0..12).map(|round| wait(2, round * 1_000, 1_000, 12_000)));
        let short = Sample::new(&retained(3, 6, body.clone()), |_| true).unwrap();
        assert_eq!(short.tree.sites.len(), 48);
        assert_eq!(
            short.line_ends,
            [13_000, 24_000, 36_000, 24_000, 25_000, 13_000]
        );

        let sample = Sample::new(&retained(6_000, 6, body), |_| true).unwrap();
        let bounds = &sample.loops[&0];
        assert_eq!(bounds.first_steady_round, 1);
        assert_eq!(
            (bounds.trips, bounds.start, bounds.end),
            (6_000, 0, 72_000_000)
        );
        assert_eq!(sample.tree.sites.len(), 64);
        let starts = sample
            .tree
            .sites
            .as_chunks::<16>()
            .0
            .iter()
            .map(|round| {
                [
                    round[0].start_cycles,
                    round[1].start_cycles,
                    round[2].start_cycles,
                ]
            })
            .collect::<Vec<_>>();
        assert_eq!(
            starts,
            [
                [Some(0), Some(0), Some(0)],
                [Some(1_000), Some(12_000), Some(12_000)],
                [Some(13_000), Some(24_000), Some(24_000)],
                [Some(71_977_000), Some(71_988_000), Some(71_988_000)],
            ]
        );
        assert_eq!(
            sample.line_ends,
            [
                71_977_000, 71_988_000, 72_000_000, 71_988_000, 71_989_000, 71_977_000,
            ]
        );

        let (starts, ends) = boundaries(&sample.tree).unwrap();
        assert_eq!(sample.origins[starts[&(1, 0)]].site, 1);
        assert_eq!(sample.origins[ends[&(1, 0)]].site, 3);
        assert_eq!(sample.origins[starts[&(1, 12_000)]].site, 2);
        assert_eq!(sample.origins[ends[&(1, 12_000)]].site, 3);
        let mut gaps = SampledGaps::default();
        let mut scope = |start_cycles, end_cycles| {
            let qudit = 0;
            gaps.scope(
                &sample,
                crate::exposure::IdleInterval {
                    qudit,
                    start_cycles,
                    end_cycles,
                },
                ends.get(&(qudit, start_cycles))
                    .map(|&index| sample.origins[index]),
                starts
                    .get(&(qudit, end_cycles))
                    .map(|&index| sample.origins[index]),
            )
            .unwrap()
        };
        assert_eq!(
            scope(0, 1_000),
            Some(PlacementScope::FirstRound { loop_site: 0 })
        );
        assert_eq!(
            scope(1_000, 13_000),
            Some(PlacementScope::Repeated {
                loop_site: 0,
                first_round: 1,
                rounds: 5_998,
                across_rounds: true,
            })
        );
        assert_eq!(scope(13_000, 71_977_000), None);
        assert_eq!(
            scope(71_977_000, 72_000_000),
            Some(PlacementScope::AfterLoop { loop_site: 0 })
        );

        let mut same_round = SampledGaps::default();
        let occurrence = |round, offset, sample: &Sample, gaps: &mut SampledGaps| {
            let start_cycles = 1_000 + (round - 1) * 12_000 + offset;
            gaps.scope(
                sample,
                crate::exposure::IdleInterval {
                    qudit: 1,
                    start_cycles,
                    end_cycles: start_cycles + 11_000,
                },
                Some(Origin {
                    site: 1,
                    loop_site: Some(0),
                    iteration: round,
                }),
                Some(Origin {
                    site: 2,
                    loop_site: Some(0),
                    iteration: round,
                }),
            )
        };
        assert_eq!(
            occurrence(1, 0, &sample, &mut same_round).unwrap(),
            Some(PlacementScope::Repeated {
                loop_site: 0,
                first_round: 1,
                rounds: 5_999,
                across_rounds: false,
            })
        );
        assert!(occurrence(2, 1, &sample, &mut same_round).is_err());
        assert_eq!(occurrence(2, 0, &sample, &mut same_round).unwrap(), None);
    }

    #[test]
    fn a_sync_chain_that_has_not_settled_cannot_be_extrapolated() {
        let tree = retained(
            6_000,
            4,
            vec![
                sync(&[2, 3]),
                sync(&[1, 2]),
                sync(&[0, 1]),
                wait(0, 0, 1_000, 1_000),
            ],
        );
        assert!(Sample::new(&tree, |_| true).is_err());
    }

    #[test]
    fn a_drive_fill_carries_the_tone_through_a_wait_only_loop() {
        let host = Module::read(
            include_bytes!("fixtures/wait-tone-host.mlirbc"),
            &ReadOptions::default(),
        )
        .unwrap();
        // The host carries the drive line through 32 wait/sync rounds. Its
        // only authored use of the tone is the drive that follows the loop.
        let filled = host
            .insert_idle_fills(&[FlatIdleFill {
                bytes: include_bytes!("fixtures/wait-tone-donor.mlirbc"),
                qudit: 0,
                start_cycles: 40,
                end_cycles: 120,
            }])
            .unwrap();
        let tree = filled.site_tree().unwrap();
        let mut drives = tree.sites.iter().filter(|site| site.operation == "drive");
        let repeated = drives.next().unwrap();
        assert_eq!(repeated.start_cycles, Some(40));
        assert_eq!(repeated.duration_cycles, Some(40));
        assert_eq!(repeated.shifts, [Some(120)]);
        let following = drives.next().unwrap();
        assert_eq!(following.start_cycles, Some(32 * 120));
        assert_eq!(following.duration_cycles, Some(40));
        assert!(following.shifts.is_empty());
        assert!(drives.next().is_none());
    }
}
