// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use super::{
    Error, Fill, IdleBoundary, IdleOutcome, IdleReplacement, IdleReplacementError, IdleResult,
    IdleWindow, IdleWindowStatus, Scheduled, SiteKind, SiteLineRole, SiteTree, Target,
    fixed_idle_intervals, record,
};
use crate::Site;

#[derive(Clone, Copy)]
struct Origin {
    site: usize,
    loop_site: Option<usize>,
    iteration: i64,
}

struct LoopBounds {
    trips: i64,
    start: i64,
    end: i64,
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
    fn new(tree: &SiteTree) -> IdleResult<Self> {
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
                return Err(unsupported());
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

        // Two adjacent rounds give the sites on both sides of a repeated gap.
        // The last round gives the actual boundary of the following gap.
        let first = self.tree.sites.len();
        let initial_ends = self.line_ends.clone();
        for site in body.clone() {
            self.append(&tree.sites[site], site, Some(index), 0, 0)?;
        }
        let first_ends = self.line_ends.clone();
        if trips > 1 {
            for site in body.clone() {
                self.append(&tree.sites[site], site, Some(index), 1, stride)?;
            }
            for offset in 0..sites.len() {
                let start = self.tree.sites[first + offset]
                    .start_cycles
                    .and_then(|start| start.checked_add(stride));
                if start != self.tree.sites[first + sites.len() + offset].start_cycles {
                    return Err(unsupported());
                }
            }
        }
        if trips > 2 {
            let skip = (trips - 3).checked_mul(stride).ok_or_else(unsupported)?;
            for (line, end) in self.line_ends.iter_mut().enumerate() {
                if end.checked_sub(first_ends[line]) == Some(stride) {
                    *end = end.checked_add(skip).ok_or_else(unsupported)?;
                } else if *end != initial_ends[line] {
                    return Err(unsupported());
                }
            }
            let displacement = (trips - 1).checked_mul(stride).ok_or_else(unsupported)?;
            for site in body {
                self.append(
                    &tree.sites[site],
                    site,
                    Some(index),
                    trips - 1,
                    displacement,
                )?;
            }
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
        self.loops.insert(index, LoopBounds { trips, start, end });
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
    // Use the sync as the boundary even when another pulse starts there.
    for (carrier, syncs) in super::line_syncs(sample, SiteLineRole::Drive)? {
        for (cycle, index) in syncs {
            starts.insert((carrier, cycle), index);
            ends.insert((carrier, cycle), index);
        }
    }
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
    let sample = Sample::new(original)?;
    let (starts, ends) = boundaries(&sample.tree)?;
    let syncs = super::line_syncs(&sample.tree, SiteLineRole::Drive)?;
    // The native insertion keeps authored timing fixed. Under a lane policy,
    // every drive line must be able to keep a lane without a switch penalty.
    let drive_lines = original
        .lines
        .iter()
        .filter(|line| line.role == SiteLineRole::Drive)
        .count();
    let enough_lanes =
        usize::try_from(scheduled.schedule.max_drives).is_ok_and(|lanes| lanes >= drive_lines);
    let lanes_allow_fill = !matches!(scheduled.schedule.policy, "rcp" | "alap_rcp")
        || (enough_lanes && scheduled.schedule.switch_penalty == 0);
    let mut windows = Vec::new();
    let mut recorded = Vec::new();
    let mut grouped = BTreeMap::new();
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
            let mut rounds = 1;
            let mut first_round = false;
            if let Some((left, right)) = left.zip(right)
                && let Some(loop_site) = left
                    .loop_site
                    .filter(|&index| Some(index) == right.loop_site)
            {
                let distance = right.iteration - left.iteration;
                if distance > 1 {
                    // The middle rounds are absent from the sample, not idle.
                    continue;
                }
                if distance < 0 {
                    return Err(unsupported());
                }
                let key = (gap.qudit, loop_site, left.site, right.site, distance);
                if let Some(previous) = grouped.insert(key, length) {
                    if previous != length {
                        return Err(unsupported());
                    }
                    continue;
                }
                rounds = usize::try_from(sample.loops[&loop_site].trips - distance)
                    .map_err(|_| unsupported())?;
                first_round = left.iteration == 0 && distance == 0;
            }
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
                if !first_round {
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
                    if fill.readout
                        || fill.coupling_pair.is_some()
                        || !fill.other_qudits.is_empty()
                        || fill.pulses != 1
                    {
                        return Err(IdleReplacementError::InvalidFill(
                            "a retained idle fill needs one ordinary drive on its selected carrier",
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
