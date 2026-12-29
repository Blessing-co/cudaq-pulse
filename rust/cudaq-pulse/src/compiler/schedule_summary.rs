// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, ops::Range};

use super::{
    Argument, CompileError, CompileOptions, CompiledKernel, ConfiguredControllerLimitReport,
    LineUsage, Scheduled, compile,
    schedule_usage::{line_controller, line_waveform_usage, pulses_by_line},
};
use crate::{
    Detail, DetailCondition, Error, ErrorKind, Kernel, LineRole, PulseKind, Site, SiteKind,
    SiteLineRole, SiteTree, Target, controller::LinkUsage, module::ControlAttributes,
};

pub(super) mod limits;
mod sliding;

pub(crate) use sliding::{
    RolledSliding, SlidingLaneLimits, rolled_shared_tone_violation, sliding_shared_tone_violation,
};

pub use limits::{ScheduleLimitValue, ScheduleLimitViolation};

/// Resource usage for a placed drive and readout schedule.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ScheduleSummary {
    /// Length of the placed schedule in program cycles, using minimum waits when timing can move.
    pub duration_cycles: i64,
    /// Program clock frequency in GHz.
    pub clock_ghz: f64,
    /// Whether timing and lane usage are fully known.
    pub exact: bool,
    /// Pulse count following the busier arm, by line, at each branch.
    pub pulses: usize,
    /// Shortest known time from the end of a readout to a pulse it conditions.
    pub min_feedback_cycles: Option<i64>,
    /// Simultaneous drive pulses and the configured bound.
    pub drive: LaneSummary,
    /// Simultaneous readout pulses and the configured bound.
    pub readout: LaneSummary,
    /// Resource use in physical qudit and role order.
    pub lines: Vec<LineUsage>,
    /// Readout detector resource use in controller and detector order.
    pub detectors: Vec<DetectorUsage>,
    /// Classical request, slot, and reply usage by link instance.
    pub links: Vec<LinkUsage>,
    /// Loop rows in program order, with one row for each loop with multiple trips.
    pub loops: Vec<ScheduleLoopUsage>,
    /// Pieces of a split program in shot order. Empty for an unsplit program.
    pub programs: Vec<ScheduleProgramUsage>,
    /// Diagnostics from rechecking the configured controller limits.
    pub controller_limits: ConfiguredControllerLimitReport,
    /// Violations grouped by their location, limit, and line.
    /// Unclassified diagnostics contribute a row that contains only their count.
    pub exceeded: Vec<ScheduleLimitViolation>,
}

impl ScheduleSummary {
    /// Number of controller violations and identified lane-limit violations.
    pub fn violation_count(&self) -> u64 {
        self.controller_limits
            .violation_count
            .saturating_add(u64::from(self.drive.first_violation_cycle.is_some()))
            .saturating_add(u64::from(self.readout.first_violation_cycle.is_some()))
    }
}

/// Simultaneous pulse use against a lane bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct LaneSummary {
    /// Highest concurrent pulse count when it can be computed exactly.
    pub peak: Option<i64>,
    /// Configured limit for this role.
    pub most: Option<i64>,
    /// First cycle exceeding the limit, measured before line delays.
    pub first_violation_cycle: Option<i64>,
}

/// Readout activity for one detector.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct DetectorUsage {
    /// Detector ID on its controller.
    pub detector: i64,
    /// Index of the owning controller.
    pub controller: usize,
    /// Readouts that use this detector.
    pub readouts: usize,
    /// Total duration of those readouts in program cycles.
    pub busy_cycles: i64,
    /// Busy cycles plus the configured recovery cycles for each readout.
    pub held_cycles: i64,
}

/// One retained loop, with per-line data for its first iteration.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct ScheduleLoopUsage {
    /// Number of times its body runs.
    pub trips: i64,
    /// Parent index in the loop report, when the parent has multiple trips.
    pub parent: Option<usize>,
    /// Earliest scheduled site in the first round, in program cycles.
    pub start_cycles: Option<i64>,
    /// Iteration period when all sites shift by the same amount.
    pub period_cycles: Option<i64>,
    /// Largest shift for each line, following the summary's line order.
    pub line_period_cycles: Vec<Option<i64>>,
    /// Pulse duration on each line in one round.
    pub line_busy_cycles: Vec<i64>,
    /// Whether the line's last pulse or wait ends at the round boundary.
    pub line_ends_round: Vec<bool>,
}

/// Scheduled start and local duration of a split program.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct ScheduleProgramUsage {
    /// Start cycle on the original placement.
    pub start_cycles: i64,
    /// Duration of the split piece in program cycles.
    pub duration_cycles: i64,
}

const UNSUPPORTED: Error = Error::UnsupportedControllerReport(
    "schedule summaries require concrete drive and readout placement",
);
const OVERFLOW: Error =
    Error::UnsupportedControllerReport("schedule summary counts exceed the supported range");
const MAX_DETAIL_EVENTS: usize = 1 << 16;

/// Compile and summarize a call, including a placement that exceeds controller limits.
/// Runtime qudits, if present, use the carrier IDs in slot order.
pub fn compile_summary(
    kernel: &Kernel<'_>,
    options: &CompileOptions<'_>,
    arguments: &[Argument],
    carriers: &[i64],
) -> Result<ScheduleSummary, CompileError> {
    match compile(kernel, options) {
        Ok(compiled) => compiled.summary_placed(arguments, carriers),
        Err(refused) if refused.kind() == ErrorKind::ControllerLimit => {
            // A concrete kernel can be refused before compile returns a handle.
            let options = CompileOptions {
                check_program_limits: false,
                ..*options
            };
            compile(kernel, &options)
                .and_then(|compiled| compiled.summary_placed(arguments, carriers))
                .or(Err(refused))
        }
        Err(error) => Err(error),
    }
}

impl CompiledKernel {
    /// Summarize a call without runtime qudits, even when limits refuse the placement.
    pub fn summary(&self, arguments: &[Argument]) -> Result<ScheduleSummary, CompileError> {
        self.summary_placed(arguments, &[])
    }

    /// Summarize a call with runtime qudits bound to carrier IDs in slot order.
    pub fn summary_placed(
        &self,
        arguments: &[Argument],
        carriers: &[i64],
    ) -> Result<ScheduleSummary, CompileError> {
        match self.lower_placed(arguments, carriers) {
            Ok(scheduled) => Ok(scheduled.summary()?),
            Err(refused) if refused.kind() == ErrorKind::ControllerLimit => self
                .lower_placed_inner(arguments, carriers, true)
                .and_then(|scheduled| scheduled.summary().map_err(Into::into))
                .or(Err(refused)),
            Err(error) => Err(error),
        }
    }
}

impl Scheduled {
    /// Measure the scheduled program's resource use.
    ///
    /// Pulse counts and loop metadata are computed from the retained site tree.
    /// Variable waits use their scheduled minimum durations. When pulse timelines
    /// can move independently, both lane peaks are unknown.
    /// [`CompiledKernel::summary`] can also inspect placements rejected by controller checks.
    #[doc = include_str!("../python_links/compiler/Scheduled/summary.md")]
    pub fn summary(&self) -> Result<ScheduleSummary, Error> {
        let tree = self.module.site_tree()?;
        let duration_cycles = self.duration_cycles()?;
        let timing = self.timing()?;
        let placement = Placement::read(&tree)?;
        let rolled = !placement.loops.is_empty();
        let segments = !timing.exact() || !timing.reserved.is_empty();
        let detail = if !rolled && !segments {
            self.detail()?
        } else {
            self.module.summary_detail(rolled, segments)?
        };
        let lines = summarize_lines(
            &tree,
            &placement.lines,
            &detail,
            self.target(),
            duration_cycles,
        )?;
        let loops = placement.loop_rows(&lines)?;
        let detectors = summarize_detectors(self.target(), &lines, &placement.lines)?;
        let sliding = segments
            && !self.module.classical_declarations()?.is_empty()
            && self.module.has_sliding_lane_timing()?;
        let mut window = if !rolled || placement.events <= MAX_DETAIL_EVENTS {
            LaneWindow::Expanded
        } else if !timing.exact() {
            LaneWindow::Unknown
        } else {
            isolated_round(&tree, &loops).unwrap_or(LaneWindow::Unknown)
        };
        let expanded = (matches!(window, LaneWindow::Expanded) && rolled)
            .then(|| self.module.summary_detail(false, segments))
            .transpose()?;
        let timed = expanded.as_ref().unwrap_or(&detail);
        if sliding {
            window = LaneWindow::Sliding;
        }
        let [drive, readout] = summarize_lanes(timed, &tree, self.target(), window)?;
        let mut programs = Vec::new();
        if self.programs().len() > 1 {
            for (program, &start_cycles) in self.programs().iter().zip(self.program_starts()) {
                programs.push(ScheduleProgramUsage {
                    start_cycles,
                    duration_cycles: program.duration_cycles()?,
                });
            }
        }
        let controller_limits = self.check_configured_limits()?;
        let exceeded = limits::exceeded(self.target(), &controller_limits, drive, readout);
        Ok(ScheduleSummary {
            duration_cycles,
            clock_ghz: detail.clock_ghz,
            exact: timing.exact() && drive.peak.is_some() && readout.peak.is_some(),
            pulses: lines.iter().try_fold(0_usize, |count, line| {
                count.checked_add(line.pulses).ok_or(OVERFLOW)
            })?,
            min_feedback_cycles: minimum_feedback(timed)?,
            drive,
            readout,
            lines,
            detectors,
            links: self.controller_usage(&[])?.links,
            loops,
            programs,
            controller_limits,
            exceeded,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct PulseTotals {
    count: usize,
    busy: i64,
}

impl PulseTotals {
    fn add(&mut self, other: Self, trips: i64) -> Result<(), Error> {
        let count = other
            .count
            .checked_mul(usize::try_from(trips).map_err(|_| OVERFLOW)?)
            .ok_or(OVERFLOW)?;
        let busy = other.busy.checked_mul(trips).ok_or(OVERFLOW)?;
        self.count = self.count.checked_add(count).ok_or(OVERFLOW)?;
        self.busy = self.busy.checked_add(busy).ok_or(OVERFLOW)?;
        Ok(())
    }

    fn prefer_busier(&mut self, other: Self) {
        if other.busy > self.busy {
            *self = other;
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct LineTotals {
    pulses: PulseTotals,
    readouts: PulseTotals,
}

impl LineTotals {
    fn add(&mut self, other: Self, trips: i64) -> Result<(), Error> {
        self.pulses.add(other.pulses, trips)?;
        self.readouts.add(other.readouts, trips)
    }
}

#[derive(Debug)]
struct LoopLine {
    min_shift: i64,
    max_shift: i64,
    end: i64,
}

#[derive(Debug)]
struct LoopUsage {
    trips: i64,
    parent: Option<usize>,
    start: Option<i64>,
    timing: BTreeMap<usize, LoopLine>,
    lines: BTreeMap<usize, LineTotals>,
}

#[derive(Default)]
struct Placement {
    lines: BTreeMap<usize, LineTotals>,
    loops: Vec<LoopUsage>,
    events: usize,
}

impl Placement {
    fn read(tree: &SiteTree) -> Result<Self, Error> {
        let mut result = Self::default();
        (result.lines, result.events) = result.walk(tree, 0..tree.sites.len(), &mut Vec::new())?;
        Ok(result)
    }

    fn walk(
        &mut self,
        tree: &SiteTree,
        range: Range<usize>,
        parents: &mut Vec<usize>,
    ) -> Result<(BTreeMap<usize, LineTotals>, usize), Error> {
        let mut lines = BTreeMap::<usize, LineTotals>::new();
        let mut events = 0_usize;
        let mut index = range.start;
        while index < range.end {
            let site = &tree.sites[index];
            if site.subtree_end > range.end || (site.variable && site.operation != "wait") {
                return Err(UNSUPPORTED);
            }
            match &site.kind {
                SiteKind::Loop { trips, body } => {
                    let row = self.loops.len();
                    self.loops.push(LoopUsage {
                        trips: *trips,
                        parent: parents.last().copied(),
                        start: None,
                        timing: BTreeMap::new(),
                        lines: BTreeMap::new(),
                    });
                    parents.push(row);
                    let (round, round_events) = self.walk(tree, body.clone(), parents)?;
                    parents.pop();
                    for (&line, &took) in &round {
                        lines.entry(line).or_default().add(took, *trips)?;
                    }
                    self.loops[row].lines = round;
                    events = events.saturating_add(
                        round_events
                            .max(1)
                            .saturating_mul(usize::try_from(*trips).map_err(|_| OVERFLOW)?),
                    );
                }
                SiteKind::Branch { then_arm, else_arm } => {
                    let (mut arms, then_events) = self.walk(tree, then_arm.clone(), parents)?;
                    let (other, else_events) = self.walk(tree, else_arm.clone(), parents)?;
                    for (line, took) in other {
                        let best = arms.entry(line).or_default();
                        // A probe can make one arm busier on the line while
                        // the other arm holds its detector for longer.
                        best.pulses.prefer_busier(took.pulses);
                        best.readouts.prefer_busier(took.readouts);
                    }
                    for (line, took) in arms {
                        lines.entry(line).or_default().add(took, 1)?;
                    }
                    events = events
                        .saturating_add(then_events)
                        .saturating_add(else_events)
                        .saturating_add(1);
                }
                SiteKind::Timed => {
                    let operation = site.operation.as_str();
                    if matches!(operation, "drive" | "readout" | "probe" | "wait") {
                        let (line, duration) = self.time_line(site, parents)?;
                        if operation != "wait" {
                            let totals = lines.entry(line).or_default();
                            let pulse = PulseTotals {
                                count: 1,
                                busy: duration,
                            };
                            totals.pulses.add(pulse, 1)?;
                            if operation == "readout" {
                                totals.readouts.add(pulse, 1)?;
                            }
                        }
                    }
                    events = events.saturating_add(1);
                }
                SiteKind::Sync(_) | SiteKind::Barrier => events = events.saturating_add(1),
                SiteKind::Move { .. } => return Err(UNSUPPORTED),
            }
            index = site.subtree_end;
        }
        Ok((lines, events))
    }

    fn time_line(&mut self, site: &Site, parents: &[usize]) -> Result<(usize, i64), Error> {
        let line = site.line.ok_or(UNSUPPORTED)?;
        let start = site.start_cycles.ok_or(UNSUPPORTED)?;
        let duration = site.duration_cycles.ok_or(UNSUPPORTED)?;
        let mut end = start.checked_add(duration).ok_or(OVERFLOW)?;
        if site.shifts.len() != parents.len() {
            return Err(UNSUPPORTED);
        }
        // An enclosing round includes the last occurrence of each nested loop.
        for (&index, &shift) in parents.iter().zip(&site.shifts).rev() {
            let shift = shift.ok_or(UNSUPPORTED)?;
            let row = &mut self.loops[index];
            row.start = Some(row.start.map_or(start, |old| old.min(start)));
            let on_line = row.timing.entry(line).or_insert(LoopLine {
                min_shift: shift,
                max_shift: shift,
                end,
            });
            on_line.min_shift = on_line.min_shift.min(shift);
            on_line.max_shift = on_line.max_shift.max(shift);
            on_line.end = on_line.end.max(end);
            let inside = shift.max(0).checked_mul(row.trips - 1).ok_or(OVERFLOW)?;
            end = end.checked_add(inside).ok_or(OVERFLOW)?;
        }
        Ok((line, duration))
    }

    fn loop_rows(&self, lines: &[LineUsage]) -> Result<Vec<ScheduleLoopUsage>, Error> {
        let mut positions = vec![None; self.loops.len()];
        let mut rows = Vec::new();
        for (index, row) in self
            .loops
            .iter()
            .enumerate()
            .filter(|(_, row)| row.trips > 1)
        {
            let period = row
                .timing
                .values()
                .next()
                .map(|line| line.min_shift)
                .filter(|period| {
                    row.timing
                        .values()
                        .all(|line| line.min_shift == *period && line.max_shift == *period)
                });
            let close = match (row.start, period) {
                (Some(start), Some(period)) => Some(start.checked_add(period).ok_or(OVERFLOW)?),
                _ => None,
            };
            positions[index] = Some(rows.len());
            rows.push(ScheduleLoopUsage {
                trips: row.trips,
                parent: row.parent.and_then(|parent| positions[parent]),
                start_cycles: row.start,
                period_cycles: period,
                line_period_cycles: lines
                    .iter()
                    .map(|line| row.timing.get(&line.line).map(|timing| timing.max_shift))
                    .collect(),
                line_busy_cycles: lines
                    .iter()
                    .map(|line| {
                        let usage = row.lines.get(&line.line).copied().unwrap_or_default();
                        usage.pulses.busy
                    })
                    .collect(),
                line_ends_round: lines
                    .iter()
                    .map(|line| {
                        close.is_some()
                            && row.timing.get(&line.line).map(|timing| timing.end) == close
                    })
                    .collect(),
            });
        }
        Ok(rows)
    }
}

fn summarize_lines(
    tree: &SiteTree,
    totals: &BTreeMap<usize, LineTotals>,
    detail: &Detail,
    target: &Target,
    duration_cycles: i64,
) -> Result<Vec<LineUsage>, Error> {
    if tree.lines.len() != detail.lines.len() {
        return Err(UNSUPPORTED);
    }
    let control = target.export_control_system();
    let pulses = pulses_by_line(detail)?;
    let mut lines = Vec::with_capacity(tree.lines.len());
    for (index, (site, entry)) in tree.lines.iter().zip(&detail.lines).enumerate() {
        let qudit = site.carrier.ok_or(UNSUPPORTED)?;
        let role = match (site.role, entry.role.as_str()) {
            (SiteLineRole::Drive, "drive") => LineRole::Drive,
            (SiteLineRole::Readout, "readout") => LineRole::Readout,
            _ => return Err(UNSUPPORTED),
        };
        if entry.qudit != Some(qudit) {
            return Err(UNSUPPORTED);
        }
        let controller = line_controller(control, &entry.role, qudit);
        let usage = totals.get(&index).copied().unwrap_or_default().pulses;
        let (tones, waveform_samples) =
            line_waveform_usage(detail, &pulses[index], control, controller)?;
        lines.push(LineUsage {
            line: index,
            role,
            qudit,
            controller,
            pulses: usage.count,
            busy_cycles: usage.busy,
            idle_cycles: duration_cycles.checked_sub(usage.busy).ok_or(OVERFLOW)?,
            tones,
            waveform_samples,
        });
    }
    lines.sort_by_key(|line| (line.qudit, line.role));
    Ok(lines)
}

fn summarize_detectors(
    target: &Target,
    lines: &[LineUsage],
    totals: &BTreeMap<usize, LineTotals>,
) -> Result<Vec<DetectorUsage>, Error> {
    let control = target.export_control_system();
    let mut rows = Vec::new();
    for (controller, config) in control["controllers"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let Some(assignments) = target.controller_detectors(controller) else {
            continue;
        };
        let recovery = config["limits"]["detector_recovery_cycles"]
            .as_i64()
            .unwrap_or(0);
        let mut detectors = BTreeMap::<i64, PulseTotals>::new();
        for line in lines
            .iter()
            .filter(|line| line.role == LineRole::Readout && line.controller == Some(controller))
        {
            if let Some(&detector) = assignments.get(&line.qudit) {
                let usage = totals.get(&line.line).copied().unwrap_or_default();
                detectors
                    .entry(detector)
                    .or_default()
                    .add(usage.readouts, 1)?;
            }
        }
        for (detector, usage) in detectors {
            let held_cycles = recovery
                .checked_mul(i64::try_from(usage.count).map_err(|_| OVERFLOW)?)
                .and_then(|cycles| cycles.checked_add(usage.busy))
                .ok_or(OVERFLOW)?;
            rows.push(DetectorUsage {
                detector,
                controller,
                readouts: usage.count,
                busy_cycles: usage.busy,
                held_cycles,
            });
        }
    }
    Ok(rows)
}

#[derive(Clone, Copy)]
enum LaneWindow<'a> {
    Unknown,
    Sliding,
    Expanded,
    FirstRound { period: i64, sites: &'a [Site] },
}

fn isolated_round<'a>(tree: &'a SiteTree, loops: &[ScheduleLoopUsage]) -> Option<LaneWindow<'a>> {
    let [row] = loops else {
        return None;
    };
    let period = row.period_cycles.filter(|&period| period > 0)?;
    let mut root = None;
    let mut index = 0;
    while let Some(site) = tree.sites.get(index) {
        match &site.kind {
            SiteKind::Loop { body, trips } if root.is_none() && *trips == row.trips => {
                root = Some(tree.sites.get(body.clone())?);
            }
            SiteKind::Sync(_) => {}
            SiteKind::Timed if lane_role(site).is_none() && site.operation != "probe" => {}
            _ => return None,
        }
        index = site.subtree_end;
    }
    let sites = root?;
    // The site tree supplies the shift of every pulse in the retained body.
    // A pulse in a nested loop or moving by another period cannot use this sweep.
    sites
        .iter()
        .filter(|site| lane_role(site).is_some())
        .all(|site| site.shifts == [Some(period)])
        .then_some(LaneWindow::FirstRound { period, sites })
}

fn lane_role(site: &Site) -> Option<usize> {
    match site.operation.as_str() {
        "drive" => Some(0),
        "readout" => Some(1),
        _ => None,
    }
}

fn lane_span(
    start: Option<i64>,
    duration: Option<i64>,
    qudit: Option<i64>,
    role: usize,
    control: &ControlAttributes,
) -> Result<(i64, i64), Error> {
    let delay = control.line_delay_cycles(role == 1, qudit.ok_or(UNSUPPORTED)?);
    let start = start
        .ok_or(UNSUPPORTED)?
        .checked_sub(delay)
        .ok_or(OVERFLOW)?;
    let end = start
        .checked_add(duration.ok_or(UNSUPPORTED)?)
        .ok_or(OVERFLOW)?;
    Ok((start, end))
}

pub(super) fn drive_lanes_over_limit(
    detail: &Detail,
    tree: &SiteTree,
    target: &Target,
) -> Result<bool, Error> {
    let [drive, _] = summarize_lanes(detail, tree, target, LaneWindow::Expanded)?;
    Ok(drive.first_violation_cycle.is_some())
}

fn summarize_lanes(
    detail: &Detail,
    tree: &SiteTree,
    target: &Target,
    mut window: LaneWindow<'_>,
) -> Result<[LaneSummary; 2], Error> {
    let control = target.export_control_system();
    let limits = [
        control["max_concurrent_drives"].as_i64(),
        control["max_concurrent_readouts"].as_i64(),
    ];
    let mut lanes = limits.map(|most| LaneSummary {
        peak: None,
        most,
        first_violation_cycle: None,
    });
    if matches!(window, LaneWindow::Sliding) {
        return Ok(lanes);
    }
    let mut edges = [Vec::new(), Vec::new()];
    if let LaneWindow::FirstRound { sites, .. } = window
        && !sites
            .iter()
            .any(|site| matches!(site.kind, SiteKind::Branch { .. }))
    {
        // With no branch arms to resolve, timed sites describe the complete
        // first round even when the controller detail compresses its events.
        for (site, role) in sites
            .iter()
            .filter_map(|site| lane_role(site).map(|role| (site, role)))
        {
            let qudit = site
                .line
                .and_then(|line| tree.lines.get(line))
                .and_then(|line| line.carrier);
            let (start, end) = lane_span(
                site.start_cycles,
                site.duration_cycles,
                qudit,
                role,
                target.native_control(),
            )?;
            if start < end {
                let unconditional: &[DetailCondition] = &[];
                edges[role].extend([(start, 1, unconditional), (end, -1, unconditional)]);
            }
        }
    } else {
        if let LaneWindow::FirstRound { sites, .. } = window {
            let plays = sites
                .iter()
                .filter(|site| lane_role(site).is_some())
                .count();
            let initial = detail
                .pulses
                .iter()
                .filter(|pulse| pulse.iteration == [0])
                .count();
            if plays != initial {
                window = LaneWindow::Unknown;
            }
        }
        for pulse in &detail.pulses {
            let role = match pulse.kind {
                PulseKind::Drive => 0,
                PulseKind::Readout => 1,
                PulseKind::Probe => continue,
            };
            match window {
                LaneWindow::Unknown => continue,
                LaneWindow::FirstRound { .. } if pulse.iteration != [0] => continue,
                _ => {}
            }
            let (start, end) = lane_span(
                pulse.start_cycles,
                pulse.duration_cycles,
                pulse.qudit,
                role,
                target.native_control(),
            )?;
            if start < end {
                let path = pulse.conditions.as_slice();
                edges[role].extend([(start, 1, path), (end, -1, path)]);
            }
        }
    }
    for (index, mut events) in edges.into_iter().enumerate() {
        let kind = [PulseKind::Drive, PulseKind::Readout][index];
        let has_pulses = !events.is_empty() || detail.pulses.iter().any(|pulse| pulse.kind == kind);
        if !has_pulses {
            lanes[index].peak = Some(0);
        } else if !matches!(window, LaneWindow::Unknown) {
            events.sort_unstable_by_key(|&(cycle, delta, _)| (cycle, delta));
            if let LaneWindow::FirstRound { period, .. } = window
                && let Some((first, last)) = events.first().zip(events.last())
                && last.0.checked_sub(first.0).ok_or(OVERFLOW)? > period
            {
                // Lane occupations from different rounds can overlap once line delays are removed.
                continue;
            }
            lanes[index].peak = Some(0);
            let mut active = LaneActivity::default();
            for at_cycle in events.chunk_by(|a, b| a.0 == b.0) {
                for &(_, delta, conditions) in at_cycle {
                    active.change(conditions, delta);
                }
                let lane = &mut lanes[index];
                lane.peak = Some(lane.peak.unwrap_or(0).max(active.simultaneous));
                if lane.most.is_some_and(|limit| active.simultaneous > limit) {
                    lane.first_violation_cycle.get_or_insert(at_cycle[0].0);
                }
            }
        }
    }
    Ok(lanes)
}

#[derive(Default)]
struct LaneActivity {
    simultaneous: i64,
    branches: BTreeMap<i64, [Self; 2]>,
}

impl LaneActivity {
    fn change(&mut self, conditions: &[DetailCondition], delta: i64) {
        let Some((condition, nested)) = conditions.split_first() else {
            self.simultaneous += delta;
            return;
        };
        // Sibling branches can coexist. Within a branch, only one arm can play.
        let arms = self.branches.entry(condition.branch).or_default();
        let before = arms[0].simultaneous.max(arms[1].simultaneous);
        arms[usize::from(condition.arm)].change(nested, delta);
        let after = arms[0].simultaneous.max(arms[1].simultaneous);
        self.simultaneous += after - before;
        if after == 0 {
            self.branches.remove(&condition.branch);
        }
    }
}

fn minimum_feedback(detail: &Detail) -> Result<Option<i64>, Error> {
    let readouts: BTreeMap<_, _> = detail
        .pulses
        .iter()
        .filter_map(|pulse| {
            let index = i64::try_from(pulse.index).ok()?;
            (pulse.kind == PulseKind::Readout).then_some((index, pulse))
        })
        .collect();
    let mut minimum = None;
    for pulse in &detail.pulses {
        for readout in pulse.conditions.iter().flat_map(|arm| &arm.readouts) {
            let Some(readout) = readouts.get(readout) else {
                continue;
            };
            let start = pulse.start_cycles.ok_or(UNSUPPORTED)?;
            let readout_end = readout
                .start_cycles
                .ok_or(UNSUPPORTED)?
                .checked_add(readout.duration_cycles.ok_or(UNSUPPORTED)?)
                .ok_or(OVERFLOW)?;
            let gap = start.checked_sub(readout_end).ok_or(OVERFLOW)?;
            minimum = Some(minimum.map_or(gap, |old: i64| old.min(gap)));
        }
    }
    Ok(minimum)
}
