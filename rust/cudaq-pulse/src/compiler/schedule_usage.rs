// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{borrow::Cow, collections::BTreeSet, ops::Range};

use serde_json::Value;

use super::{Scheduled, check_schedule};
use crate::{
    Detail, Error, ErrorCode, ErrorKind, LineRole, NativeError, Pulse, PulseKind, SiteKind,
    SiteLineRole,
    controller::{IndexedPulseLengths, PulseLengthReport, PulseLengthViolation},
    export::shape_key,
    module::TargetControllerLimits,
};

/// Diagnostics from checking an already placed schedule against controller limits.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct ConfiguredControllerLimitReport {
    /// Diagnostics in program order, with bounded samples for summarized checks.
    pub violations: Vec<String>,
    /// Total including violations omitted from a bounded sample.
    pub violation_count: u64,
    pub(super) sampled_pulse_lengths: Vec<SampledPulseLengths>,
    indexed_pulse_lengths: Vec<(IndexedPulseLengths, Option<usize>)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SampledPulseLengths {
    pub(super) samples: Range<usize>,
    pub(super) exceeded: Vec<PulseLengthViolation>,
}

impl ConfiguredControllerLimitReport {
    /// Read a zero-based violation in the complete report, including pulse
    /// lengths omitted from [`Self::violations`]. A retained loop is indexed
    /// without visiting its other iterations.
    pub fn violation(&self, mut index: u64) -> Result<Option<Cow<'_, str>>, Error> {
        if index >= self.violation_count {
            return Ok(None);
        }
        for (pulses, program) in &self.indexed_pulse_lengths {
            let first = pulses.samples.start as u64;
            if index < first {
                break;
            }
            let offset = index - first;
            let sample_count = pulses.samples.len() as u64;
            if offset < sample_count {
                break;
            }
            let count = pulses.count();
            if offset < count {
                let message = pulses.get(offset)?;
                return Ok(Some(Cow::Owned(match program {
                    Some(program) => format!("program {program}: {message}"),
                    None => message,
                })));
            }
            index -= count - sample_count;
        }
        Ok(usize::try_from(index)
            .ok()
            .and_then(|index| self.violations.get(index))
            .map(|message| Cow::Borrowed(message.as_str())))
    }

    pub(crate) fn index_pulse_lengths(
        &mut self,
        index: Option<IndexedPulseLengths>,
        program: Option<usize>,
    ) {
        if let Some(mut index) = index {
            index.prepend(self.violations.len());
            self.indexed_pulse_lengths.push((index, program));
        }
    }

    pub(crate) fn add(&mut self, violations: Vec<String>, count: u64, program: Option<usize>) {
        self.violation_count = self.violation_count.saturating_add(count);
        if let Some(index) = program {
            self.violations.extend(
                violations
                    .into_iter()
                    .map(|message| format!("program {index}: {message}")),
            );
        } else {
            self.violations.extend(violations);
        }
    }

    fn record(&mut self, result: Result<(), Error>, program: Option<usize>) -> Result<(), Error> {
        let (violations, count) = match result {
            Ok(()) => return Ok(()),
            Err(Error::ControllerLimit { violations })
            | Err(Error::ControlSystemLimit { violations })
            | Err(Error::UnclockedAlignment { violations, .. }) => {
                let count = violations.len() as u64;
                (violations, count)
            }
            Err(Error::Compilation {
                error:
                    NativeError {
                        message: Some(violation),
                        ..
                    },
                code: ErrorCode::ControllerLimit,
            }) => (vec![violation], 1),
            Err(Error::SummarizedControllerLimit {
                violations,
                minimum_pulses,
            }) => self.record_sampled_pulse_lengths(violations, minimum_pulses.into()),
            Err(Error::SummarizedPulseLengthLimits { violations, pulses }) => {
                self.record_sampled_pulse_lengths(violations, pulses)
            }
            Err(error) if error.kind() == ErrorKind::ControllerLimit => {
                (vec![error.to_string()], 1)
            }
            Err(error) => return Err(error),
        };
        self.add(violations, count, program);
        Ok(())
    }

    fn record_sampled_pulse_lengths(
        &mut self,
        mut violations: Vec<String>,
        pulses: PulseLengthReport,
    ) -> (Vec<String>, u64) {
        let count = (violations.len() as u64).saturating_add(pulses.violation_count);
        let first = self.violations.len() + violations.len();
        self.sampled_pulse_lengths.push(SampledPulseLengths {
            samples: first..first + pulses.diagnostics.len(),
            exceeded: pulses.exceeded,
        });
        violations.extend(pulses.diagnostics);
        (violations, count)
    }
}

/// Resource usage on a concrete, fixed, flat drive and readout schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatScheduleUsage {
    /// Duration of the placed schedule in program clock cycles.
    pub duration_cycles: i64,
    /// Program clock frequency in GHz.
    pub clock_ghz: f64,
    /// Number of pulses in the schedule.
    pub pulses: usize,
    /// Simultaneous drive use and the target's drive limit.
    pub drive: LaneUsage,
    /// Simultaneous readout use and the target's readout limit.
    pub readout: LaneUsage,
    /// Lines in physical qudit and role order, with their original indices.
    pub lines: Vec<LineUsage>,
    /// Diagnostics from the controller checks, which can cap verbose output.
    pub controller_violations: Vec<String>,
    controller_violation_count: u64,
}

impl FlatScheduleUsage {
    /// Number of native controller diagnostics and exceeded lane limits.
    pub fn violation_count(&self) -> u64 {
        self.controller_violation_count
            + u64::from(self.drive.first_violation_cycle.is_some())
            + u64::from(self.readout.first_violation_cycle.is_some())
    }
}

/// Simultaneous use against the lane limit explicitly declared in the target.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LaneUsage {
    /// Peak number of simultaneous pulses for this role.
    pub peak: i64,
    /// Declared concurrency limit, when specified.
    pub most: Option<i64>,
    /// First cycle that exceeds the declared limit, before line delays.
    pub first_violation_cycle: Option<i64>,
}

/// Usage of one drive or readout line.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LineUsage {
    /// Line index in the scheduled module.
    pub line: usize,
    /// Drive or readout role.
    pub role: LineRole,
    /// Physical carrier ID served by the line.
    pub qudit: i64,
    /// Owner's index in target controller order, when resolved.
    pub controller: Option<usize>,
    /// Number of pulses on the line.
    pub pulses: usize,
    /// Sum of pulse durations in program cycles.
    pub busy_cycles: i64,
    /// Schedule duration minus summed pulse durations, in program cycles.
    pub idle_cycles: i64,
    /// Number of distinct pulse frequencies on the line.
    pub tones: usize,
    /// Sample storage used by distinct waveform shapes and lengths.
    pub waveform_samples: u64,
}

const UNSUPPORTED: Error = Error::UnsupportedControllerReport(
    "flat schedule usage requires fixed drive and readout timing without loops, branches, or calls",
);

const OVERFLOW: Error =
    Error::UnsupportedControllerReport("the flat schedule usage counts exceed the supported range");

impl Scheduled {
    /// Check a placed schedule against its configured hardware and instruction limits.
    /// This also works after lowering with `CompileOptions::check_program_limits` disabled.
    /// Existing splits are checked in shot order at their current placement.
    pub fn check_configured_limits(&self) -> Result<ConfiguredControllerLimitReport, Error> {
        self.check_configured_limits_with_pulse_diagnostics(|_| {
            crate::controller::PULSE_LENGTH_SAMPLE_LIMIT
        })
    }

    pub(crate) fn check_configured_limits_with_pulse_diagnostics(
        &self,
        diagnostic_limit: fn(u64) -> usize,
    ) -> Result<ConfiguredControllerLimitReport, Error> {
        let target = self.target();
        let configured = TargetControllerLimits::for_target(target);
        let programs = self.programs();
        let mut report = ConfiguredControllerLimitReport::default();
        for (index, program) in programs.iter().enumerate() {
            let part = (programs.len() > 1).then_some(index);
            report.record(
                program
                    .module
                    .check_target_program_limits(program.schedule.readout_latency, target),
                part,
            )?;
            if let Some(limits) = &configured {
                let mut pulses = None;
                let result = limits.check_with_pulse_diagnostics(
                    &program.module,
                    diagnostic_limit,
                    Some(&mut pulses),
                );
                report.index_pulse_lengths(pulses, part);
                report.record(result, part)?;
            }
            if target.has_instruction_limits() {
                let violations = super::split::instruction_violations(program)?;
                let count = violations.len() as u64;
                report.add(violations, count, part);
            }
        }
        Ok(report)
    }

    /// Measure the placed schedule and check its declared controller and lane limits.
    ///
    /// To inspect a placement that controller checks would refuse, compile with
    /// `CompileOptions::check_program_limits` disabled before lowering.
    pub fn flat_usage(&self) -> Result<FlatScheduleUsage, Error> {
        let sites = self.module.site_tree()?;
        if sites
            .sites
            .iter()
            .any(|site| site.variable || !matches!(site.kind, SiteKind::Timed | SiteKind::Sync(_)))
            || sites
                .lines
                .iter()
                .any(|line| !matches!(line.role, SiteLineRole::Drive | SiteLineRole::Readout))
        {
            return Err(UNSUPPORTED);
        }
        let timing = self.timing()?;
        if !timing.exact() || !timing.reserved.is_empty() {
            return Err(UNSUPPORTED);
        }

        let detail = self.detail()?;
        let duration_cycles = self.duration_cycles()?;
        let target = self.target();
        let control = target.export_control_system();
        if detail
            .pulses
            .iter()
            .any(|pulse| pulse.kind == PulseKind::Probe)
        {
            return Err(UNSUPPORTED);
        }
        let pulses_by_line = pulses_by_line(&detail)?;

        let mut lines = Vec::with_capacity(detail.lines.len());
        let mut drive_edges = Vec::new();
        let mut readout_edges = Vec::new();
        for (line, pulses) in pulses_by_line.iter().enumerate() {
            let entry = &detail.lines[line];
            let qudit = entry.qudit.ok_or(UNSUPPORTED)?;
            let (role, edges) = match entry.role.as_str() {
                "drive" => (LineRole::Drive, &mut drive_edges),
                "readout" => (LineRole::Readout, &mut readout_edges),
                _ => return Err(UNSUPPORTED),
            };
            let controller = line_controller(control, &entry.role, qudit);
            let delay = target
                .native_control()
                .line_delay_cycles(role == LineRole::Readout, qudit);
            let mut busy_cycles = 0_i64;
            for pulse in pulses {
                let start = pulse.start_cycles.ok_or(UNSUPPORTED)?;
                let length = pulse.duration_cycles.ok_or(UNSUPPORTED)?;
                let start = start.checked_sub(delay).ok_or(OVERFLOW)?;
                let end = start.checked_add(length).ok_or(OVERFLOW)?;
                busy_cycles = busy_cycles.checked_add(length).ok_or(OVERFLOW)?;
                if end > start {
                    edges.extend([(start, 1), (end, -1)]);
                }
            }
            let (tones, waveform_samples) =
                line_waveform_usage(&detail, pulses, control, controller)?;
            lines.push(LineUsage {
                line,
                role,
                qudit,
                controller,
                pulses: pulses.len(),
                busy_cycles,
                idle_cycles: duration_cycles.checked_sub(busy_cycles).ok_or(OVERFLOW)?,
                tones,
                waveform_samples,
            });
        }
        lines.sort_by_key(|row| (row.qudit, row.role));
        let limits = TargetControllerLimits::for_target(target);
        let mut report = ConfiguredControllerLimitReport::default();
        report.record(
            check_schedule(
                &self.module,
                self.schedule.readout_latency,
                target,
                limits.as_ref(),
            ),
            None,
        )?;
        Ok(FlatScheduleUsage {
            duration_cycles,
            clock_ghz: detail.clock_ghz,
            pulses: detail.pulses.len(),
            drive: lane_usage(drive_edges, control["max_concurrent_drives"].as_i64()),
            readout: lane_usage(readout_edges, control["max_concurrent_readouts"].as_i64()),
            lines,
            controller_violations: report.violations,
            controller_violation_count: report.violation_count,
        })
    }
}

pub(super) fn pulses_by_line(detail: &Detail) -> Result<Vec<Vec<&Pulse>>, Error> {
    let mut lines = vec![Vec::new(); detail.lines.len()];
    for pulse in &detail.pulses {
        let line = pulse
            .line
            .and_then(|index| lines.get_mut(index))
            .ok_or(UNSUPPORTED)?;
        line.push(pulse);
    }
    Ok(lines)
}

pub(super) fn line_controller(control: &Value, role: &str, qudit: i64) -> Option<usize> {
    let controllers = control["controllers"].as_array()?;
    if controllers.len() == 1 {
        return Some(0);
    }
    let row = control["line_owners"]
        .as_array()?
        .iter()
        .find(|row| row["qudit"].as_i64() == Some(qudit) && row["role"].as_str() == Some(role))?;
    usize::try_from(row["controller"].as_u64()?)
        .ok()
        .filter(|&index| index < controllers.len())
}

fn lane_usage(mut edges: Vec<(i64, i64)>, most: Option<i64>) -> LaneUsage {
    edges.sort_unstable();
    let mut lane = LaneUsage {
        peak: 0,
        most,
        first_violation_cycle: None,
    };
    let mut active = 0;
    // Sum all changes at a cycle so a finished pulse releases its lane
    // before any pulse starting on that cycle contributes to the peak.
    for endpoints in edges.chunk_by(|a, b| a.0 == b.0) {
        active += endpoints.iter().map(|&(_, delta)| delta).sum::<i64>();
        lane.peak = lane.peak.max(active);
        if most.is_some_and(|bound| active > bound) {
            lane.first_violation_cycle.get_or_insert(endpoints[0].0);
        }
    }
    lane
}

pub(super) fn line_waveform_usage(
    detail: &Detail,
    pulses: &[&Pulse],
    control: &Value,
    controller: Option<usize>,
) -> Result<(usize, u64), Error> {
    let [num, den] = controller.map_or([1, 1], |owner| {
        let rate = &control["controllers"][owner]["samples_per_controller_cycle"];
        [rate[0].as_u64().unwrap_or(1), rate[1].as_u64().unwrap_or(1)]
    });
    let tones: BTreeSet<_> = pulses
        .iter()
        .filter_map(|pulse| pulse.frequency_hz)
        .map(|hz| if hz == 0.0 { 0 } else { hz.to_bits() })
        .collect();
    Ok((tones.len(), waveform_samples(detail, pulses, num, den)?))
}

pub(crate) fn waveform_samples(
    detail: &Detail,
    pulses: &[&Pulse],
    num: u64,
    den: u64,
) -> Result<u64, Error> {
    let mut shapes = Vec::new();
    let mut total = 0_u64;
    for pulse in pulses {
        let length = pulse.duration_cycles.ok_or(UNSUPPORTED)?;
        if let Some(shape) = shape_key(pulse.waveform.and_then(|index| detail.waveform(index))) {
            let entry = (shape, length);
            if shapes.contains(&entry) {
                continue;
            }
            shapes.push(entry);
        }
        let length = u64::try_from(length).map_err(|_| UNSUPPORTED)?;
        if den == 0 {
            return Err(UNSUPPORTED);
        }
        let samples = (u128::from(length) * u128::from(num)).div_ceil(u128::from(den));
        let samples = u64::try_from(samples).map_err(|_| OVERFLOW)?;
        total = total.checked_add(samples).ok_or(OVERFLOW)?;
    }
    Ok(total)
}
