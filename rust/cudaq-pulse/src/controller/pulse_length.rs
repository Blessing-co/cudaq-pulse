// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, ops::Range};

use crate::{Error, Event, EventKind, EventLayout, EventTable, Module, ReadOptions, Scheduled};

pub(crate) const PULSE_LENGTH_SAMPLE_LIMIT: usize = 64;

pub(super) fn eager_pulse_length_diagnostics(count: u64) -> usize {
    if count <= 10_000 {
        count as usize
    } else {
        PULSE_LENGTH_SAMPLE_LIMIT
    }
}

/// Drive and readout pulses shorter than a controller's minimum duration.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MinimumPulseReport {
    /// Number of violations, counting each execution of a rolled loop.
    pub violation_count: u64,
    /// One entry per offending schedule line, ordered by line number.
    pub exceeded: Vec<MinimumPulseViolation>,
    /// A bounded prefix of the diagnostics in schedule traversal order.
    pub diagnostics: Vec<String>,
}

/// The minimum-pulse violations on one schedule line.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MinimumPulseViolation {
    /// The controller for an automatic check with more than one controller.
    pub controller: Option<String>,
    /// Line index in the schedule.
    pub line: i64,
    /// Number of violating pulse executions on this line.
    pub count: u64,
    /// Shortest violating pulse duration in the clock used by the check.
    pub shortest_cycles: u64,
    /// Required minimum duration in the clock used by the check.
    pub minimum_cycles: u64,
    /// Earliest violation start in the clock used by the check.
    pub first_cycle: i64,
}

/// The duration bound exceeded by a drive or readout pulse.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum PulseLengthBound {
    /// Shortest allowed duration in the controller's cycles.
    Minimum(u64),
    /// Longest allowed duration in the controller's cycles.
    Maximum(u64),
}

impl PulseLengthBound {
    pub(crate) const fn cycles(self) -> u64 {
        match self {
            Self::Minimum(cycles) | Self::Maximum(cycles) => cycles,
        }
    }

    pub(crate) const fn limit_name(self) -> &'static str {
        match self {
            Self::Minimum(_) => "min_pulse_cycles",
            Self::Maximum(_) => "max_pulse_cycles",
        }
    }

    const fn comparison(self) -> &'static str {
        match self {
            Self::Minimum(_) => "shorter",
            Self::Maximum(_) => "longer",
        }
    }
}

/// Pulse-length violations grouped by schedule line and bound.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PulseLengthViolation {
    /// The controller label when an automatic check has multiple controllers.
    pub controller: Option<String>,
    /// Line index in the schedule.
    pub line: i64,
    /// Number of violating pulse executions for this bound on the line.
    pub count: u64,
    /// Shortest or longest offending duration in the controller's cycles.
    pub duration_cycles: u64,
    /// Configuration bound this group exceeds.
    pub bound: PulseLengthBound,
    /// Earliest violation start in the controller's cycles.
    pub first_cycle: i64,
}

/// A bounded diagnostic sample and full counts for pulse-length violations.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PulseLengthReport {
    /// Total pulse-length violations, counting every execution.
    pub violation_count: u64,
    /// One group per line and bound.
    pub exceeded: Vec<PulseLengthViolation>,
    /// A bounded sample of the pulse diagnostics.
    pub diagnostics: Vec<String>,
}

impl PulseLengthReport {
    pub(crate) fn into_minimum_report(self) -> MinimumPulseReport {
        MinimumPulseReport {
            violation_count: self.violation_count,
            exceeded: self
                .exceeded
                .into_iter()
                .map(|row| {
                    debug_assert!(matches!(row.bound, PulseLengthBound::Minimum(_)));
                    MinimumPulseViolation {
                        controller: row.controller,
                        line: row.line,
                        count: row.count,
                        shortest_cycles: row.duration_cycles,
                        minimum_cycles: row.bound.cycles(),
                        first_cycle: row.first_cycle,
                    }
                })
                .collect(),
            diagnostics: self.diagnostics,
        }
    }
}

impl From<MinimumPulseReport> for PulseLengthReport {
    fn from(report: MinimumPulseReport) -> Self {
        Self {
            violation_count: report.violation_count,
            exceeded: report
                .exceeded
                .into_iter()
                .map(|row| PulseLengthViolation {
                    controller: row.controller,
                    line: row.line,
                    count: row.count,
                    duration_cycles: row.shortest_cycles,
                    bound: PulseLengthBound::Minimum(row.minimum_cycles),
                    first_cycle: row.first_cycle,
                })
                .collect(),
            diagnostics: report.diagnostics,
        }
    }
}

/// Count drives and readout pulses shorter than `minimum_cycles`.
///
/// Both the bound and the returned times use program cycles. The report reads
/// retained loops once for the counts and emits up to `diagnostic_limit`
/// individual diagnostics. Pass zero to request only the counts. The schedule
/// must have concrete pulse timing and constant loop trips. Placed pulse
/// definitions are expanded on a copy for the check.
///
/// # Errors
///
/// Returns an error when the schedule timing cannot be read or represented.
pub fn minimum_pulse_report(
    scheduled: &Scheduled,
    minimum_cycles: u64,
    diagnostic_limit: usize,
) -> Result<MinimumPulseReport, Error> {
    if minimum_cycles == 0 {
        return Ok(MinimumPulseReport::default());
    }
    check_pulse_lengths(
        &scheduled.pulse_length_events()?,
        |_| diagnostic_limit,
        |_, _| {
            Some(PulseLengthLimits {
                minimum: minimum_cycles,
                maximum: None,
                clock_ratio: [1, 1],
                controller: None,
            })
        },
        None,
    )
    .map(PulseLengthReport::into_minimum_report)
}

/// Copy just the drive and readout timing, expanding calls without changing
/// the scheduled module that the caller will use.
pub(crate) fn pulse_length_events(module: &Module) -> Result<EventTable, Error> {
    let projected = module.without_coupling_lines()?;
    let events = projected.as_ref().unwrap_or(module).events(-1)?;
    if events.layout != EventLayout::Calls {
        return Ok(events);
    }
    let expanded = match projected {
        Some(copy) => copy,
        None => Module::read(&module.serialize()?, &ReadOptions::default())?,
    };
    expanded.run_passes(&["pulse-expand-calls"])?;
    expanded.events(-1)
}

#[derive(Clone, Copy)]
pub(crate) struct PulseLengthLimits<'a> {
    pub minimum: u64,
    pub maximum: Option<u64>,
    pub clock_ratio: [i64; 2],
    pub controller: Option<&'a str>,
}

pub(crate) fn check_pulse_lengths<'a>(
    events: &EventTable,
    diagnostic_limit: impl FnOnce(u64) -> usize,
    limit: impl Fn(bool, i64) -> Option<PulseLengthLimits<'a>>,
    index: Option<&mut Option<IndexedPulseLengths>>,
) -> Result<PulseLengthReport, Error> {
    let mut report = PulseLengthReport::default();
    let mut check = LengthCheck {
        events: events.root_events(),
        limit: &limit,
        exceeded: BTreeMap::new(),
    };
    let violations = check.collect(0, check.events.len(), Some(1))?;
    for violation in check.exceeded.into_values() {
        report.violation_count = add_count(report.violation_count, violation.count)?;
        report.exceeded.push(violation);
    }
    let diagnostic_limit = diagnostic_limit(report.violation_count);
    let line_order = report
        .exceeded
        .iter()
        .any(|row| matches!(row.bound, PulseLengthBound::Maximum(_)));
    if diagnostic_limit != 0 {
        if line_order {
            let mut previous = None;
            for row in &report.exceeded {
                if report.diagnostics.len() == diagnostic_limit {
                    break;
                }
                if previous != Some(row.line) {
                    write_samples(
                        &violations,
                        &mut Vec::new(),
                        diagnostic_limit,
                        Some(row.line),
                        &mut report.diagnostics,
                    )?;
                    previous = Some(row.line);
                }
            }
        } else {
            write_samples(
                &violations,
                &mut Vec::new(),
                diagnostic_limit,
                None,
                &mut report.diagnostics,
            )?;
        }
    }
    if let Some(index) = index
        && report.violation_count > report.diagnostics.len() as u64
    {
        let mut block = IndexedBlock::default();
        if line_order {
            let mut previous = None;
            for row in &report.exceeded {
                if previous != Some(row.line) {
                    block.extend(&violations, Some(row.line))?;
                    previous = Some(row.line);
                }
            }
        } else {
            block.extend(&violations, None)?;
        }
        *index = Some(IndexedPulseLengths {
            samples: 0..report.diagnostics.len(),
            block,
        });
    }
    Ok(report)
}

struct LengthCheck<'a, 'controller> {
    events: &'a [Event],
    limit: &'a dyn Fn(bool, i64) -> Option<PulseLengthLimits<'controller>>,
    exceeded: BTreeMap<(i64, PulseLengthBound), PulseLengthViolation>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PulseViolation<S> {
    kind: &'static str,
    line: i64,
    qudit: i64,
    cycle: i64,
    length: u64,
    bound: PulseLengthBound,
    controller: Option<String>,
    clock_ratio: [i64; 2],
    shifts: S,
}

enum Violations<'a> {
    Pulse(PulseViolation<&'a [Option<i64>]>),
    Loop {
        trips: i64,
        body: Vec<Violations<'a>>,
    },
}

/// Compact index into the complete list represented by a sample.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct IndexedPulseLengths {
    pub samples: Range<usize>,
    block: IndexedBlock,
}

impl IndexedPulseLengths {
    pub(crate) fn count(&self) -> u64 {
        self.block.count
    }

    pub(crate) fn get(&self, index: u64) -> Result<String, Error> {
        self.block.get(index, &mut Vec::new())
    }

    pub(crate) fn prepend(&mut self, count: usize) {
        self.samples.start += count;
        self.samples.end += count;
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct IndexedBlock {
    count: u64,
    entries: Vec<(u64, IndexedViolation)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum IndexedViolation {
    Pulse(PulseViolation<Vec<Option<i64>>>),
    Loop(IndexedBlock),
}

impl IndexedBlock {
    fn extend(&mut self, violations: &[Violations<'_>], line: Option<i64>) -> Result<(), Error> {
        for violation in violations {
            let (count, entry) = match violation {
                Violations::Pulse(pulse) if line.is_none_or(|line| pulse.line == line) => {
                    let entry = PulseViolation {
                        kind: pulse.kind,
                        line: pulse.line,
                        qudit: pulse.qudit,
                        cycle: pulse.cycle,
                        length: pulse.length,
                        bound: pulse.bound,
                        controller: pulse.controller.clone(),
                        clock_ratio: pulse.clock_ratio,
                        shifts: pulse.shifts.to_vec(),
                    };
                    (1, IndexedViolation::Pulse(entry))
                }
                Violations::Pulse(_) => continue,
                Violations::Loop { trips, body } => {
                    let mut block = Self::default();
                    block.extend(body, line)?;
                    let count = block.count.checked_mul(*trips as u64).ok_or(
                        Error::UnsupportedControllerReport(
                            "violation count exceeds the supported range",
                        ),
                    )?;
                    (count, IndexedViolation::Loop(block))
                }
            };
            if count != 0 {
                self.count = add_count(self.count, count)?;
                self.entries.push((self.count, entry));
            }
        }
        Ok(())
    }

    fn get(&self, index: u64, rounds: &mut Vec<i64>) -> Result<String, Error> {
        let position = self.entries.partition_point(|(end, _)| *end <= index);
        let (_, entry) = &self.entries[position];
        match entry {
            IndexedViolation::Pulse(pulse) => pulse.render(rounds),
            IndexedViolation::Loop(body) => {
                let start = position
                    .checked_sub(1)
                    .map_or(0, |previous| self.entries[previous].0);
                let index = index - start;
                rounds.push((index / body.count) as i64);
                body.get(index % body.count, rounds)
            }
        }
    }
}

impl Violations<'_> {
    fn on_line(&self, line: i64) -> bool {
        match self {
            Self::Pulse(pulse) => pulse.line == line,
            Self::Loop { body, .. } => body.iter().any(|violation| violation.on_line(line)),
        }
    }
}

fn add_count(left: u64, right: u64) -> Result<u64, Error> {
    left.checked_add(right)
        .ok_or(Error::UnsupportedControllerReport(
            "violation count exceeds the supported range",
        ))
}

impl<'a> LengthCheck<'a, '_> {
    fn collect(
        &mut self,
        mut index: usize,
        end: usize,
        count: Option<u64>,
    ) -> Result<Vec<Violations<'a>>, Error> {
        let mut violations = Vec::new();
        while index < end {
            let event = &self.events[index];
            if event.subtree_end > end {
                return Err(Error::InvalidNativeOutput {
                    operation: "read minimum-pulse report",
                    reason: "loop body extends outside its enclosing schedule",
                });
            }
            match &event.kind {
                EventKind::Loop { trips } => {
                    if *trips <= 0 {
                        return Err(Error::UnsupportedControllerReport(
                            "minimum-pulse report requires a known loop trip count",
                        ));
                    }
                    let repeated = count.and_then(|count| count.checked_mul(*trips as u64));
                    let trips = *trips;
                    let body = self.collect(index + 1, event.subtree_end, repeated)?;
                    if !body.is_empty() {
                        violations.push(Violations::Loop { trips, body });
                    }
                }
                EventKind::Call { .. } => {
                    return Err(Error::UnsupportedControllerReport(
                        "minimum-pulse report requires inlined pulse definitions",
                    ));
                }
                EventKind::Timed {
                    kind,
                    line,
                    qudit,
                    duration_cycles,
                } if matches!(kind.as_str(), "drive" | "readout") => {
                    let qudit = qudit.ok_or(Error::UnsupportedControllerReport(
                        "minimum-pulse report requires a bound qudit",
                    ))?;
                    if let Some(limit) = (self.limit)(kind == "readout", qudit) {
                        let duration =
                            duration_cycles.ok_or(Error::UnsupportedControllerReport(
                                "minimum-pulse report requires a concrete duration",
                            ))?;
                        let length = u64::try_from(own_cycles(duration, limit.clock_ratio)?)
                            .map_err(|_| Error::InvalidNativeOutput {
                                operation: "read minimum-pulse report",
                                reason: "negative pulse duration",
                            })?;
                        let exceeded = if length < limit.minimum {
                            Some(PulseLengthBound::Minimum(limit.minimum))
                        } else {
                            limit
                                .maximum
                                .filter(|&most| length > most)
                                .map(PulseLengthBound::Maximum)
                        };
                        if let Some(bound) = exceeded {
                            let cycle =
                                event
                                    .start_cycles
                                    .ok_or(Error::UnsupportedControllerReport(
                                        "minimum-pulse report requires a concrete start",
                                    ))?;
                            let first_cycle = own_cycles(cycle, limit.clock_ratio)?;
                            let row = self.exceeded.entry((*line, bound)).or_insert_with(|| {
                                PulseLengthViolation {
                                    controller: limit.controller.map(str::to_owned),
                                    line: *line,
                                    count: 0,
                                    duration_cycles: length,
                                    bound,
                                    first_cycle,
                                }
                            });
                            let count = count.ok_or(Error::UnsupportedControllerReport(
                                "violation count exceeds the supported range",
                            ))?;
                            row.count = add_count(row.count, count)?;
                            row.duration_cycles = match bound {
                                PulseLengthBound::Minimum(_) => row.duration_cycles.min(length),
                                PulseLengthBound::Maximum(_) => row.duration_cycles.max(length),
                            };
                            row.first_cycle = row.first_cycle.min(first_cycle);
                            violations.push(Violations::Pulse(PulseViolation {
                                kind: if kind == "readout" {
                                    "readout"
                                } else {
                                    "drive"
                                },
                                line: *line,
                                qudit,
                                cycle,
                                length,
                                bound,
                                controller: limit.controller.map(str::to_owned),
                                clock_ratio: limit.clock_ratio,
                                shifts: &event.shifts,
                            }));
                        }
                    }
                }
                EventKind::Timed { .. } => {}
            }
            index = event.subtree_end;
        }
        Ok(violations)
    }
}

fn write_samples(
    violations: &[Violations<'_>],
    rounds: &mut Vec<i64>,
    limit: usize,
    line: Option<i64>,
    output: &mut Vec<String>,
) -> Result<(), Error> {
    for violation in violations {
        if output.len() == limit {
            break;
        }
        if line.is_some_and(|selected| !violation.on_line(selected)) {
            continue;
        }
        match violation {
            Violations::Pulse(pulse) => {
                output.push(pulse.render(rounds)?);
            }
            Violations::Loop { trips, body } => {
                for round in 0..*trips {
                    if output.len() == limit {
                        break;
                    }
                    rounds.push(round);
                    write_samples(body, rounds, limit, line, output)?;
                    rounds.pop();
                }
            }
        }
    }
    Ok(())
}

impl<S: AsRef<[Option<i64>]>> PulseViolation<S> {
    fn render(&self, rounds: &[i64]) -> Result<String, Error> {
        let at = self.at_rounds(rounds)?;
        let Self {
            kind,
            line,
            qudit,
            length,
            bound,
            ..
        } = self;
        let prefix = self
            .controller
            .as_ref()
            .map_or_else(String::new, |controller| format!("{controller}: "));
        Ok(format!(
            "{prefix}line {line} ({kind} of qudit {qudit}): the {kind} at {at} lasts {length} \
             cycles; the controller plays none {} than {} (Controller.{})",
            bound.comparison(),
            bound.cycles(),
            bound.limit_name(),
        ))
    }

    fn at_rounds(&self, rounds: &[i64]) -> Result<i64, Error> {
        let shifts = self.shifts.as_ref();
        if rounds.len() != shifts.len() {
            return Err(Error::InvalidNativeOutput {
                operation: "read minimum-pulse report",
                reason: "invalid loop shift count",
            });
        }
        let mut at = self.cycle;
        for (&round, &shift) in rounds.iter().zip(shifts) {
            if round == 0 {
                continue;
            }
            at = shift
                .and_then(|shift| shift.checked_mul(round))
                .and_then(|shift| at.checked_add(shift))
                .ok_or(Error::UnsupportedControllerReport(
                    "minimum-pulse report requires concrete loop shifts",
                ))?;
        }
        own_cycles(at, self.clock_ratio)
    }
}

fn own_cycles(cycles: i64, [numerator, denominator]: [i64; 2]) -> Result<i64, Error> {
    if numerator <= 0 || denominator <= 0 {
        return Err(Error::UnsupportedControllerReport(
            "minimum-pulse report requires a positive controller clock ratio",
        ));
    }
    let product = i128::from(cycles) * i128::from(numerator);
    let denominator = i128::from(denominator);
    let rounded =
        product.div_euclid(denominator) + i128::from(product.rem_euclid(denominator) != 0);
    i64::try_from(rounded).map_err(|_| {
        Error::UnsupportedControllerReport("controller cycle overflows the supported range")
    })
}
