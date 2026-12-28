// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller configuration and resource reports.

pub(crate) mod acquisition;
mod coupling;
mod description;
pub(crate) mod file;
mod function_cost;
mod line_display;
mod lines;
mod motion;
mod operation_cost;
mod processor;
mod settings;
mod update_bus;
mod usage;

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{ControllerLimits, Error, Scheduled, compiler::ConfiguredControllerLimitReport};

pub use coupling::{CouplingLine, CouplingLineOptions};
pub use description::{
    ControllerDescription, ControllerDescriptionError, ControllerDescriptionProblem,
    ControllerWiring, installed_descriptions, load_controller,
};
pub use function_cost::FunctionCost;
pub(crate) use lines::readout_drive_field_default;
pub use lines::{
    DriveLine, DriveLineOptions, LineError, LineOptions, ReadoutLine, ReadoutReturnDelay,
    ReadoutSource,
};
pub use motion::MoveLine;
pub use operation_cost::{OpClass, OpCounts, OpCycles};
pub use processor::{Processor, ProcessorError, ProcessorLink, StandaloneFunctionUsage};
pub use settings::{Capability, ControllerSettings, PeerLatency};
pub use update_bus::{UpdateBus, UpdateBusError};
pub(crate) use usage::report_usage;
pub use usage::{
    ControllerProcessors, ControllerUsage, FunctionUsage, LimitExceeded, LinkUsage,
    ObservedFunctionCost, OperationObservations, ProcessorStaticLimits, ProcessorTrafficLimits,
    ProcessorUsage, StaticFunctionCost, StaticProcessorCost, UsageReport,
};
mod pulse_length;
mod shot_display;
pub(crate) use pulse_length::{
    IndexedPulseLengths, PULSE_LENGTH_SAMPLE_LIMIT, PulseLengthLimits, check_pulse_lengths,
    pulse_length_events,
};
pub use pulse_length::{
    MinimumPulseReport, MinimumPulseViolation, PulseLengthBound, PulseLengthReport,
    PulseLengthViolation, minimum_pulse_report,
};

pub(crate) fn limit_error(violations: Vec<String>, system: bool) -> Error {
    if system {
        Error::ControlSystemLimit { violations }
    } else {
        Error::ControllerLimit { violations }
    }
}

pub(crate) fn write_limit_error<'a>(
    f: &mut fmt::Formatter<'_>,
    system: bool,
    violations: impl IntoIterator<Item = &'a String>,
    count: u64,
) -> fmt::Result {
    const SHOWN: u64 = 10;
    f.write_str(if system {
        "the program does not fit the control system:\n  "
    } else {
        "the program exceeds the controller's limits:\n  "
    })?;
    for (index, message) in violations.into_iter().take(SHOWN as usize).enumerate() {
        if index != 0 {
            f.write_str("\n  ")?;
        }
        f.write_str(message)?;
    }
    if count > SHOWN {
        write!(f, "\n  ... and {} more", count - SHOWN)?;
    }
    Ok(())
}

/// Check an already placed schedule against the target or explicit controller limits.
///
/// `None` uses the schedule's target configuration. Passing [`ControllerLimits`]
/// instead checks its supplied limits across the placed schedule, including
/// the total instruction count when limited. For a split shot, each piece is
/// checked at its existing placement and its diagnostics are prefixed with its
/// program index. Pulse-length checks list every detected occurrence through
/// 10,000 violations and keep a bounded sample above that count. Use
/// [`ConfiguredControllerLimitReport::violation`] to read any occurrence.
/// Only violations known for the given placement are reported.
#[doc = include_str!("python_links/controller/check.md")]
pub fn check(
    lowered: &Scheduled,
    limits: Option<&ControllerLimits<'_>>,
) -> Result<ConfiguredControllerLimitReport, Error> {
    let Some(limits) = limits else {
        return lowered.check_configured_limits_with_pulse_diagnostics(
            pulse_length::eager_pulse_length_diagnostics,
        );
    };

    let programs = lowered.programs();
    let mut report = ConfiguredControllerLimitReport::default();
    for (index, program) in programs.iter().enumerate() {
        let mut pulses = None;
        let diagnosed = program.check_limits_with_pulse_diagnostics(
            limits,
            pulse_length::eager_pulse_length_diagnostics,
            Some(&mut pulses),
        )?;
        let part = (programs.len() > 1).then_some(index);
        report.index_pulse_lengths(pulses, part);
        report.add(diagnosed.violations, diagnosed.violation_count, part);
    }
    Ok(report)
}

pub(crate) fn nonnegative_count(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| {
        let cycles = value.as_f64()?;
        (cycles >= 0.0 && cycles < u64::MAX as f64 && cycles.fract() == 0.0)
            .then_some(cycles as u64)
    })
}

/// Which lines share a controller's waveform storage.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[doc = include_str!("python_links/controller/WaveformMemoryScope.md")]
pub enum WaveformMemoryScope {
    /// Each line has its own waveform memory.
    #[default]
    PerLine,
    /// One memory serves all lines and stores each shared waveform once.
    Shared,
}

impl WaveformMemoryScope {
    pub(crate) fn from_value(value: &Value) -> Option<Self> {
        Self::deserialize(value).ok()
    }
}

impl fmt::Display for WaveformMemoryScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::PerLine => "per_line",
            Self::Shared => "shared",
        })
    }
}

/// How a controller handles its oscillators between pieces of a shot.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ShotTones {
    /// Keep running through the gap between programs.
    Continue,
    /// Reset the oscillator phase at the start of each program.
    Restart,
}

/// Where a shot may split into several programs.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramCut {
    /// Split a loop only at a round boundary.
    #[default]
    Round,
    /// Split at any point where every line is idle.
    Idle,
}

/// The settings a controller states for one shot. Times are in nanoseconds.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShotOptions {
    /// Time to arm and receive the next trigger.
    #[serde(skip_serializing_if = "is_zero")]
    #[doc = include_str!("python_links/controller/ShotOptions/overhead.md")]
    pub overhead: f64,
    /// Transfer time per readout result.
    #[serde(skip_serializing_if = "is_zero")]
    #[doc = include_str!("python_links/controller/ShotOptions/result_transfer.md")]
    pub result_transfer: f64,
    /// Period on which shots start.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("python_links/controller/ShotOptions/period.md")]
    pub period: Option<f64>,
    /// Maximum programs allowed in a shot.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("python_links/controller/ShotOptions/programs_per_shot.md")]
    pub programs_per_shot: Option<u64>,
    /// Time between consecutive programs in a shot.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("python_links/controller/ShotOptions/program_gap.md")]
    pub program_gap: Option<f64>,
    /// Oscillator behavior across a gap, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("python_links/controller/ShotOptions/tones_across_programs.md")]
    pub tones_across_programs: Option<ShotTones>,
    /// Whether an outcome remains available to the next program.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    #[doc = include_str!("python_links/controller/ShotOptions/outcomes_across_programs.md")]
    pub outcomes_across_programs: bool,
    /// Where a break between programs is permitted.
    #[serde(skip_serializing_if = "is_round")]
    #[doc = include_str!("python_links/controller/ShotOptions/cut_at.md")]
    pub cut_at: ProgramCut,
}

fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

fn is_round(value: &ProgramCut) -> bool {
    *value == ProgramCut::Round
}

/// A controller's validated shot settings.
#[doc = include_str!("python_links/controller/Shot.md")]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shot(ShotOptions);

/// Refusal of a controller's shot settings.
#[derive(Debug)]
pub enum ShotError {
    /// A setting has an invalid value.
    InvalidValue {
        /// Name of the setting.
        field: &'static str,
        /// Constraint the value must satisfy.
        expected: &'static str,
    },
    /// A dictionary has an unknown field or the wrong value type.
    InvalidDictionary(serde_json::Error),
}

impl fmt::Display for ShotError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidValue { field, expected } => {
                write!(formatter, "Shot.{field} must be {expected}")
            }
            Self::InvalidDictionary(error) => write!(formatter, "invalid controller shot: {error}"),
        }
    }
}

impl std::error::Error for ShotError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidDictionary(error) => Some(error),
            Self::InvalidValue { .. } => None,
        }
    }
}

impl Shot {
    /// Validate a controller's shot settings.
    pub fn new(options: ShotOptions) -> Result<Self, ShotError> {
        for (field, value) in [
            ("overhead", Some(options.overhead)),
            ("result_transfer", Some(options.result_transfer)),
            ("program_gap", options.program_gap),
        ] {
            if value.is_some_and(|value| !value.is_finite() || value < 0.0) {
                return Err(ShotError::InvalidValue {
                    field,
                    expected: "a finite time, 0 or more",
                });
            }
        }
        if options
            .period
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(ShotError::InvalidValue {
                field: "period",
                expected: "a finite time greater than 0",
            });
        }
        if options.programs_per_shot == Some(0) {
            return Err(ShotError::InvalidValue {
                field: "programs_per_shot",
                expected: "an integer of at least 1",
            });
        }
        Ok(Self(options))
    }

    /// Read the shot dictionary stored in a quantum system file.
    pub fn from_dict(data: &Value) -> Result<Self, ShotError> {
        if !data.is_object() {
            return Err(ShotError::InvalidDictionary(serde::de::Error::custom(
                "expected a mapping",
            )));
        }
        Self::new(ShotOptions::deserialize(data).map_err(ShotError::InvalidDictionary)?)
    }

    /// Read the validated settings, including defaults.
    pub fn options(&self) -> &ShotOptions {
        &self.0
    }

    /// Write only the stated settings, with times in nanoseconds.
    #[doc = include_str!("python_links/controller/Shot/as_dict.md")]
    pub fn as_dict(&self) -> Value {
        serde_json::to_value(&self.0).expect("validated shot settings are serializable")
    }
}
