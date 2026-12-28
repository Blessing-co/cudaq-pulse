// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::{
    Boundaries, GapIdentity, IdleOutcome, IdleReplacement, IdleReplacementError, IdleResult,
    IdleWindow, IdleWindowStatus, Origin, Sample, Scheduled, SiteKind, SiteLineRole, SiteTree,
    Target, end_of, fixed_idle_intervals, unsupported,
};
use crate::compiler::check_schedule;
use crate::compiler::idle::{AuthoredAnchor, Fill, RecordedFill, other_loops, record};
use crate::exposure::IdleInterval;
use crate::module::{SourceIdleDrive, TargetControllerLimits};
use crate::{CompileError, Error, ErrorKind, FrontendDiagnostic, Module};

#[derive(Clone, Copy)]
struct PlannedWindow {
    interval: IdleInterval,
    left: Option<Origin>,
    right: Option<Origin>,
    rounds: usize,
    across_rounds: bool,
    status: IdleWindowStatus,
    terminal: Option<usize>,
}

impl PlannedWindow {
    fn length(self) -> i64 {
        self.interval.end_cycles - self.interval.start_cycles
    }
}

struct SourceBoundaries {
    starts: Boundaries,
    ends: Boundaries,
    cuts: BTreeMap<i64, BTreeSet<i64>>,
    other_syncs: BTreeMap<i64, Vec<(i64, Origin)>>,
}

#[derive(Clone, Copy)]
struct LineEnd {
    cycles: i64,
    loop_site: Option<usize>,
    shift_known: bool,
}

fn anchored_syncs(sample: &Sample) -> IdleResult<BTreeSet<usize>> {
    let mut ends = vec![None::<LineEnd>; sample.tree.lines.len()];
    let mut anchored = BTreeSet::new();
    for (site, origin) in sample.tree.sites.iter().zip(&sample.origins) {
        if let SiteKind::Sync(lines) = &site.kind {
            let lines = lines.iter().flatten().copied();
            // The first line reaching the latest cycle determines the sync.
            // A sync can follow a known zero shift, including a round that
            // begins after an authored drive and initially ends at once.
            let latest = lines
                .clone()
                .filter_map(|line| ends[line])
                .reduce(|a, b| if a.cycles >= b.cycles { a } else { b });
            let shift_known = latest.is_some_and(|end| {
                end.shift_known && (origin.iteration == 0 || end.loop_site == origin.loop_site)
            });
            if shift_known && origin.loop_site.is_some() && origin.iteration == 1 {
                anchored.insert(origin.site);
            }
            let end = LineEnd {
                cycles: end_of(site)?,
                loop_site: origin.loop_site,
                shift_known,
            };
            for line in lines {
                ends[line] = Some(end);
            }
        } else if let Some(line) = site.line {
            let cycles = end_of(site)?;
            if ends[line].is_none_or(|previous| previous.cycles <= cycles) {
                ends[line] = Some(LineEnd {
                    cycles,
                    loop_site: origin.loop_site,
                    shift_known: true,
                });
            }
        }
    }
    Ok(anchored)
}

impl SourceBoundaries {
    fn new(sample: &Sample) -> IdleResult<Self> {
        let anchored = anchored_syncs(sample)?;
        let starts = crate::compiler::idle::idle_operation_starts(&sample.tree);
        let mut result = Self {
            starts,
            ends: BTreeMap::new(),
            cuts: BTreeMap::new(),
            other_syncs: BTreeMap::new(),
        };
        for (&(carrier, _), &index) in &result.starts {
            result
                .ends
                .entry((carrier, end_of(&sample.tree.sites[index])?))
                .or_insert(index);
        }
        let mut sync_starts = BTreeMap::new();
        for (index, (site, &origin)) in sample.tree.sites.iter().zip(&sample.origins).enumerate() {
            let SiteKind::Sync(lines) = &site.kind else {
                continue;
            };
            let start = site.start_cycles.ok_or_else(unsupported)?;
            for &line in lines.iter().flatten() {
                let line = sample.tree.lines[line];
                let Some(qudit) = line.carrier.filter(|_| line.role == SiteLineRole::Drive) else {
                    continue;
                };
                // A top-level sync also cuts a window between two loops. Keep
                // the initial syncs as source anchors for fills that start at zero.
                if anchored.contains(&origin.site) || (origin.loop_site.is_none() && start > 0) {
                    sync_starts.entry((qudit, start)).or_insert(index);
                    result.ends.insert((qudit, start), index);
                    result.cuts.entry(qudit).or_default().insert(start);
                } else {
                    result
                        .other_syncs
                        .entry(qudit)
                        .or_default()
                        .push((start, origin));
                }
            }
        }
        result.starts.extend(sync_starts);
        Ok(result)
    }

    fn plans(&self, sample: &Sample, threshold: i64) -> IdleResult<Vec<PlannedWindow>> {
        let mut singles = Vec::new();
        let mut grouped = BTreeMap::<GapIdentity, PlannedWindow>::new();
        for gap in fixed_idle_intervals(&sample.tree, threshold, None, true)? {
            let cuts = self.cuts.get(&gap.qudit).into_iter().flat_map(|cuts| {
                cuts.range((
                    std::ops::Bound::Excluded(gap.start_cycles),
                    std::ops::Bound::Excluded(gap.end_cycles),
                ))
            });
            let mut start = gap.start_cycles;
            for end in cuts.copied().chain(std::iter::once(gap.end_cycles)) {
                let interval = IdleInterval {
                    start_cycles: start,
                    end_cycles: end,
                    ..gap
                };
                let left = self
                    .ends
                    .get(&(gap.qudit, start))
                    .map(|&index| sample.origins[index]);
                let right = self
                    .starts
                    .get(&(gap.qudit, end))
                    .map(|&index| sample.origins[index]);
                start = end;
                let mut plan = PlannedWindow {
                    interval,
                    left,
                    right,
                    rounds: 1,
                    across_rounds: false,
                    status: IdleWindowStatus::NoFill,
                    terminal: None,
                };
                let Some((left, right, loop_site)) = left.zip(right).and_then(|(left, right)| {
                    left.loop_site
                        .filter(|&site| right.loop_site == Some(site))
                        .map(|site| (left, right, site))
                }) else {
                    singles.push(plan);
                    continue;
                };
                let distance = right.iteration - left.iteration;
                if distance > 1 {
                    continue;
                }
                if distance < 0 {
                    return Err(unsupported());
                }
                plan.across_rounds = distance == 1;
                let key = (gap.qudit, loop_site, left.site, right.site, distance);
                plan.rounds = usize::try_from(sample.loops[&loop_site].trips - distance)
                    .map_err(|_| unsupported())?;
                if let Some(first) = grouped.get_mut(&key) {
                    if first.length() != plan.length() && left.site != right.site {
                        first.status = IdleWindowStatus::RoundsDiffer;
                    }
                    continue;
                }
                if left.iteration > sample.loops[&loop_site].first_steady_round {
                    return Err(unsupported());
                }
                if left.iteration != 0 {
                    // The window is absent in the first round, so this span
                    // describes the rounds in the steady suffix only.
                    plan.rounds -= 1;
                    plan.status = IdleWindowStatus::RoundsDiffer;
                }
                if plan.status == IdleWindowStatus::NoFill
                    && plan.across_rounds
                    && self.other_syncs.get(&gap.qudit).is_some_and(|syncs| {
                        syncs.iter().any(|&(cycle, origin)| {
                            origin.loop_site == Some(loop_site)
                                && origin.iteration == right.iteration
                                && origin.site <= left.site
                                && interval.start_cycles <= cycle
                                && cycle < end
                        })
                    })
                {
                    plan.status = IdleWindowStatus::ToneChangesNextRound;
                }
                grouped.insert(key, plan);
            }
        }
        singles.extend(grouped.into_values());
        singles.sort_by_key(|plan| {
            (
                plan.interval.qudit,
                plan.left.map(|left| left.site),
                plan.interval.start_cycles,
            )
        });
        Ok(singles)
    }
}

fn match_terminal_windows(sample: &Sample, plans: &mut [PlannedWindow]) -> IdleResult<()> {
    for index in 0..plans.len() {
        let plan = plans[index];
        if !plan.across_rounds || plan.status != IdleWindowStatus::NoFill {
            continue;
        }
        let left = plan.left.ok_or_else(unsupported)?;
        let loop_site = left.loop_site.ok_or_else(unsupported)?;
        let last = sample.loops[&loop_site].trips - 1;
        let terminal = plans.iter().position(|outer| {
            !outer.across_rounds
                && outer.right.is_none()
                && outer.interval.qudit == plan.interval.qudit
                && outer.left.is_some_and(|end| {
                    end.site == left.site
                        && end.loop_site == left.loop_site
                        && end.iteration == last
                })
                && outer.length() >= plan.length()
        });
        if let Some(terminal) = terminal {
            plans[index].terminal = Some(terminal);
        } else {
            plans[index].status = IdleWindowStatus::RoundsDiffer;
        }
    }
    Ok(())
}

pub(super) fn replace<'a>(
    scheduled: &Scheduled,
    target: &Target,
    original: &SiteTree,
    sample: &Sample,
    duration: i64,
    threshold: i64,
    rule_for: impl Fn(i64) -> Option<&'a IdleReplacement<'a>>,
) -> IdleResult<IdleOutcome> {
    let source = scheduled.prepared_idle_source().ok_or_else(unsupported)?;
    let bounds = SourceBoundaries::new(sample)?;
    let (mut plans, rules): (Vec<_>, Vec<_>) = bounds
        .plans(sample, threshold)?
        .into_iter()
        .filter_map(|plan| Some((plan, rule_for(plan.interval.qudit)?)))
        .filter(|(plan, rule)| plan.length() >= rule.threshold_cycles)
        .unzip();
    match_terminal_windows(sample, &mut plans)?;
    let attempt = SourceAttempt {
        scheduled,
        target,
        original,
        prepared: source.site_tree()?,
        source,
        duration,
        bounds,
        plans,
        rules,
    };
    attempt.try_windows()
}

struct SourceAttempt<'a, 'rule> {
    scheduled: &'a Scheduled,
    target: &'a Target,
    original: &'a SiteTree,
    prepared: SiteTree,
    source: &'a Module,
    duration: i64,
    bounds: SourceBoundaries,
    plans: Vec<PlannedWindow>,
    rules: Vec<&'rule IdleReplacement<'rule>>,
}

enum TrialRefusal {
    Uncompared,
    Moved {
        site: Option<i64>,
        original: i64,
        updated: Option<i64>,
    },
    Timing,
}

impl TrialRefusal {
    fn status(&self) -> IdleWindowStatus {
        match self {
            Self::Uncompared => IdleWindowStatus::AuthoredTimingUncompared,
            Self::Moved { .. } | Self::Timing => IdleWindowStatus::DriveLaneConflict,
        }
    }

    fn error(self, scheduled: &Scheduled, original: &SiteTree) -> IdleReplacementError {
        let name = scheduled
            .target
            .idle_sites
            .as_deref()
            .map_or("kernel", |source| source.kernel);
        let message = match self {
            Self::Uncompared => format!(
                "idle replacement: with the idle windows of {name}() filled, the schedule lists \
                 the rounds of its loops in loops of another shape, and whether an operation \
                 moved was not checked: its operations run more than 65536 times, the most that \
                 are compared one by one"
            ),
            Self::Moved {
                site,
                original: start,
                updated,
            } => {
                let operation = site
                    .and_then(|number| {
                        original
                            .sites
                            .iter()
                            .find(|site| site.number == Some(number))
                    })
                    .map_or_else(
                        || "an operation".to_owned(),
                        |site| scheduled.idle_boundary(site).to_string(),
                    );
                let moved = updated.map_or_else(
                    || "moved".to_owned(),
                    |at| format!("starts at cycle {at} instead of {start}"),
                );
                format!(
                    "idle replacement: with the idle windows of {name}() filled, {operation} {moved}"
                )
            }
            Self::Timing => format!(
                "idle replacement: with the idle windows of {name}() filled, the authored schedule changed"
            ),
        };
        CompileError::Native {
            error: Error::FrontendDiagnostic {
                kind: ErrorKind::Timing,
                diagnostic: Box::new(FrontendDiagnostic::new(message)),
            },
            location: None,
        }
        .into()
    }
}

impl SourceAttempt<'_, '_> {
    fn base_status(&self, index: usize) -> IdleWindowStatus {
        let plan = self.plans[index];
        let rule = self.rules[index];
        if plan.status != IdleWindowStatus::NoFill {
            plan.status
        } else if plan.rounds == 1 && plan.interval.start_cycles == 0 && !rule.leading {
            IdleWindowStatus::Leading
        } else if plan.rounds == 1 && plan.interval.end_cycles == self.duration && !rule.trailing {
            IdleWindowStatus::Trailing
        } else {
            IdleWindowStatus::NoFill
        }
    }

    fn try_windows(&self) -> IdleResult<IdleOutcome> {
        let eligible: Vec<_> = self
            .rules
            .iter()
            .enumerate()
            .map(|(index, rule)| {
                self.base_status(index) == IdleWindowStatus::NoFill && rule.fill.is_some()
            })
            .collect();
        match self.place(&eligible)? {
            Ok(outcome) => return Ok(self.report(outcome)),
            Err(refused) if !matches!(self.scheduled.schedule.policy, "rcp" | "alap_rcp") => {
                return Err(refused.error(self.scheduled, self.original));
            }
            Err(_) => {}
        }
        let mut kept = vec![false; eligible.len()];
        let mut refusals = vec![None; eligible.len()];
        let mut best = None;
        for (index, eligible) in eligible.into_iter().enumerate() {
            if !eligible {
                continue;
            }
            kept[index] = true;
            match self.place(&kept)? {
                Ok(outcome) => best = Some(outcome),
                Err(refused) => {
                    kept[index] = false;
                    refusals[index] = Some(refused.status());
                }
            }
        }
        let mut outcome = match best {
            Some(outcome) => outcome,
            None => self
                .place(&kept)?
                .map_err(|refusal| refusal.error(self.scheduled, self.original))?,
        };
        for (window, refusal) in outcome.windows.iter_mut().zip(refusals) {
            if let Some(refusal) = refusal {
                window.status = refusal;
            }
        }
        Ok(self.report(outcome))
    }

    fn report(&self, mut outcome: IdleOutcome) -> IdleOutcome {
        outcome.windows = outcome
            .windows
            .into_iter()
            .zip(&self.rules)
            .filter_map(|(window, rule)| {
                (window.cycles() > 0 && window.cycles() >= rule.threshold_cycles).then_some(window)
            })
            .collect();
        outcome
    }

    fn place(&self, selected: &[bool]) -> IdleResult<Result<IdleOutcome, TrialRefusal>> {
        let mut intervals: Vec<_> = self.plans.iter().map(|plan| plan.interval).collect();
        let mut windows = Vec::with_capacity(self.plans.len());
        let mut recorded = Vec::new();
        for (index, (plan, rule)) in self.plans.iter().zip(&self.rules).enumerate() {
            let interval = intervals[index];
            let mut window = IdleWindow {
                interval,
                status: self.base_status(index),
                fill_start_cycles: None,
                colour: None,
                before: plan.right.map(|boundary| {
                    self.scheduled
                        .idle_boundary(&self.original.sites[boundary.site])
                }),
                fill_name: None,
                rounds: plan.rounds,
                refusal: None,
            };
            if selected[index]
                && window.cycles() > 0
                && window.cycles() >= rule.threshold_cycles
                && let Some(fill) = rule.fill
                && let Some(fill) = record(
                    self.target,
                    &mut window,
                    rule.align,
                    Fill::Ordinary(fill),
                    None,
                    false,
                )?
            {
                if fill.readout || fill.coupling_pair.is_some() || !fill.other_qudits.is_empty() {
                    return Err(IdleReplacementError::InvalidFill(
                        "a retained source tile needs fixed drives and waits on its own line",
                    ));
                }
                if let Some(terminal) = plan.terminal {
                    intervals[terminal].start_cycles += plan.length();
                    window.rounds += 1;
                }
                window.status = IdleWindowStatus::Filled;
                window.fill_start_cycles = Some(fill.start_cycles);
                recorded.push((index, fill));
            }
            windows.push(window);
        }
        if recorded.is_empty() {
            return Ok(Ok(IdleOutcome {
                schedule: self.scheduled.clone(),
                windows,
            }));
        }
        let tiles = recorded
            .iter()
            .map(|(index, fill)| self.tile(*index, intervals[*index], fill))
            .collect::<IdleResult<Vec<_>>>()?;
        let candidate = self.source.splice_idle_drives(&tiles)?;
        candidate.schedule(&self.scheduled.schedule)?;
        let changed = candidate.site_tree()?;
        match other_loops::compare(self.original, &changed) {
            Ok(other_loops::Comparison::Uncompared) => return Ok(Err(TrialRefusal::Uncompared)),
            Ok(other_loops::Comparison::Moved {
                site,
                original,
                updated,
            }) => {
                return Ok(Err(TrialRefusal::Moved {
                    site,
                    original,
                    updated,
                }));
            }
            Ok(other_loops::Comparison::SameShape)
                if !same_authored_sites(self.original, &changed) =>
            {
                return Ok(Err(TrialRefusal::Timing));
            }
            Ok(other_loops::Comparison::SameShape | other_loops::Comparison::SameExecutions) => {}
            Err(_) => {
                return Err(IdleReplacementError::InvalidFill(
                    "an idle fill changed the authored trace",
                ));
            }
        }
        check_schedule(
            &candidate,
            self.scheduled.schedule.readout_latency,
            self.target,
            TargetControllerLimits::for_target(self.target).as_ref(),
        )?;
        let mut schedule = self.scheduled.clone();
        schedule.module = Arc::new(candidate);
        schedule.callback_source = None;
        schedule.idle_source = None;
        schedule.loaded = None;
        schedule.clear_compiled_binding();
        if schedule.duration_cycles()? != self.duration
            || !fill_executions_match(&changed, &windows, &recorded)?
        {
            return Ok(Err(TrialRefusal::Timing));
        }
        Ok(Ok(IdleOutcome {
            schedule: schedule.apply_instruction_limits()?,
            windows,
        }))
    }

    fn tile<'a>(
        &self,
        index: usize,
        interval: IdleInterval,
        fill: &'a RecordedFill,
    ) -> IdleResult<SourceIdleDrive<'a>> {
        let plan = self.plans[index];
        let source = self
            .scheduled
            .target
            .idle_sites
            .as_deref()
            .ok_or_else(unsupported)?;
        let mut left = plan.left;
        if left.is_none()
            && plan.right.is_none()
            && let Some(syncs) = self.bounds.other_syncs.get(&interval.qudit)
            && syncs.iter().all(|(_, origin)| origin.loop_site.is_none())
        {
            left = syncs.last().map(|&(_, origin)| origin);
        }
        let anchor = source
            .insertion_anchor(
                left.map(|origin| &self.original.sites[origin.site]),
                plan.right.map(|origin| &self.original.sites[origin.site]),
                interval.end_cycles == self.duration,
                plan.across_rounds,
            )
            .ok_or_else(unsupported)?;
        let (site, occurrence, after) = match anchor {
            AuthoredAnchor::End => (-1, 0, false),
            AuthoredAnchor::Before(site) | AuthoredAnchor::After(site) => {
                let after = matches!(anchor, AuthoredAnchor::After(_));
                let origin = (if after { left } else { plan.right }).ok_or_else(unsupported)?;
                let site = i64::try_from(site).map_err(|_| unsupported())?;
                let occurrence = self.original.sites[..origin.site]
                    .iter()
                    .filter(|other| other.number == Some(site))
                    .count();
                if self
                    .prepared
                    .sites
                    .iter()
                    .filter(|other| other.number == Some(site))
                    .nth(occurrence)
                    .is_none()
                {
                    return Err(unsupported());
                }
                (site, occurrence, after)
            }
        };
        Ok(SourceIdleDrive {
            bytes: &fill.bytes,
            qudit: fill.qudit,
            site,
            occurrence,
            after,
            marker: u32::try_from(index).map_err(|_| unsupported())?,
            wait_before: fill.start_cycles - interval.start_cycles,
            wait_after: interval.end_cycles - fill.start_cycles - fill.duration_cycles,
        })
    }
}

fn same_authored_sites(original: &SiteTree, candidate: &SiteTree) -> bool {
    let mut own = candidate
        .sites
        .iter()
        .filter(|site| site.number.is_none_or(|number| number >= 0));
    for plain in &original.sites {
        let Some(filled) = own.next() else {
            return false;
        };
        let same_kind = match (&plain.kind, &filled.kind) {
            (SiteKind::Loop { trips: a, .. }, SiteKind::Loop { trips: b, .. }) => a == b,
            (a, b) => a == b,
        };
        if !same_kind
            || plain.number != filled.number
            || plain.operation != filled.operation
            || plain.line != filled.line
            || plain.tone != filled.tone
            || plain.start_cycles != filled.start_cycles
            || plain.duration_cycles != filled.duration_cycles
            || plain.shifts != filled.shifts
            || plain.variable != filled.variable
        {
            return false;
        }
    }
    own.next().is_none()
}

fn fill_executions_match(
    tree: &SiteTree,
    windows: &[IdleWindow],
    recorded: &[(usize, RecordedFill)],
) -> IdleResult<bool> {
    let mut expected = vec![0; windows.len()];
    for (index, fill) in recorded {
        expected[*index] = windows[*index]
            .rounds
            .checked_mul(fill.pulses)
            .ok_or_else(unsupported)?;
    }
    let mut loops = Vec::<(usize, usize)>::new();
    let mut counts = vec![0_usize; windows.len()];
    for (index, site) in tree.sites.iter().enumerate() {
        while loops.last().is_some_and(|&(end, _)| end == index) {
            loops.pop();
        }
        let count = loops.last().map_or(1, |&(_, count)| count);
        if let SiteKind::Loop { trips, .. } = &site.kind {
            let trips = usize::try_from(*trips).map_err(|_| unsupported())?;
            loops.push((
                site.subtree_end,
                count.checked_mul(trips).ok_or_else(unsupported)?,
            ));
        } else if site.operation == "drive"
            && let Some(number) = site.number.filter(|&number| number < 0)
        {
            let tile = usize::try_from(-1 - number).map_err(|_| unsupported())?;
            let window = windows.get(tile).ok_or_else(unsupported)?;
            let start = site.start_cycles.ok_or_else(unsupported)?;
            if counts[tile] == 0
                && (start < window.interval.start_cycles
                    || end_of(site)? > window.interval.end_cycles)
            {
                return Ok(false);
            }
            counts[tile] = counts[tile].checked_add(count).ok_or_else(unsupported)?;
        }
    }
    Ok(counts == expected)
}
