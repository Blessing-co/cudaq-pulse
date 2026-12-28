// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Gate, ReadoutCalibration};
use serde_json::{Map, Number, Value, json};

use super::{Calibration, Problem, ProblemKind, SystemError, reader};

/// Published waveform settings for a DRAG rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc = include_str!("../python_links/system/DragPulse.md")]
pub struct DragPulse {
    /// Pulse duration in nanoseconds.
    #[doc = include_str!("../python_links/system/DragPulse/duration_ns.md")]
    pub duration_ns: f64,
    /// Standard deviation of the Gaussian envelope in nanoseconds.
    #[doc = include_str!("../python_links/system/DragPulse/sigma_ns.md")]
    pub sigma_ns: f64,
    /// Peak amplitude, when published.
    #[doc = include_str!("../python_links/system/DragPulse/amplitude.md")]
    pub amplitude: Option<f64>,
    /// Weight of the derivative quadrature in nanoseconds.
    #[doc = include_str!("../python_links/system/DragPulse/beta_ns.md")]
    pub beta_ns: f64,
    /// Rotation of the drive waveform in radians.
    #[doc = include_str!("../python_links/system/DragPulse/phase_rad.md")]
    pub phase_rad: f64,
    /// Published rotation in radians, when supplied in place of the amplitude.
    #[doc = include_str!("../python_links/system/DragPulse/area_rad.md")]
    pub area_rad: Option<f64>,
}

/// A calibrated frame shift.
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc = include_str!("../python_links/system/VirtualZ.md")]
pub struct VirtualZ {
    /// Angle by which the tone's phase frame advances, in radians.
    #[doc = include_str!("../python_links/system/VirtualZ/phase_rad.md")]
    pub phase_rad: f64,
}

/// Published controlled-Z timing and interaction frequency for a coupling.
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc = include_str!("../python_links/system/FluxCZ.md")]
pub struct FluxCZ {
    /// Gate duration in nanoseconds.
    #[doc = include_str!("../python_links/system/FluxCZ/duration_ns.md")]
    pub duration_ns: f64,
    /// Idle time around the gate, in nanoseconds, when published.
    #[doc = include_str!("../python_links/system/FluxCZ/buffer_ns.md")]
    pub buffer_ns: Option<f64>,
    /// Frequency at which the two qudits interact, in hertz, when published.
    #[doc = include_str!("../python_links/system/FluxCZ/interaction_frequency_hz.md")]
    pub interaction_frequency_hz: Option<f64>,
}

/// The published pulse or frame shift attached to a gate calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum CalibrationPulse {
    /// A DRAG pulse for an X or Y rotation.
    Drag(DragPulse),
    /// A frame shift for a Z, S, or T rotation.
    VirtualZ(VirtualZ),
    /// A readout waveform and its integration settings.
    Readout(ReadoutCalibration),
    /// A controlled-Z pulse for a coupled pair.
    FluxCZ(FluxCZ),
}

/// Replace or remove one calibration in a physical qudit or coupling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalibrationEdit {
    /// Gate whose calibration changes.
    pub gate: Gate,
    /// The transition of the calibration. Use `[0, 1]` for the default.
    pub transition: [usize; 2],
    /// New pulse settings, or `None` to remove the exact calibration.
    pub pulse: Option<CalibrationPulse>,
}

pub(super) fn edit_calibrations(
    rows: &mut Vec<Calibration>,
    edits: &[CalibrationEdit],
    coupling: bool,
) -> Result<(), SystemError> {
    const ORDER: [&str; 9] = ["x", "x90", "y", "y90", "z", "s", "t", "readout", "cz"];
    let rank = |gate: &str, transition| {
        let position = ORDER
            .iter()
            .position(|&name| name == gate)
            .unwrap_or(ORDER.len());
        (position, transition)
    };
    for &CalibrationEdit {
        gate,
        transition: [a, b],
        pulse,
    } in edits
    {
        if coupling != (gate == Gate::Cz) {
            return Err(pulse_problem(".gate", "is not a gate of this component"));
        }
        if a >= b || i64::try_from(b).is_err() {
            return Err(pulse_problem(".transition", "invalid transition"));
        }
        let name = json!(gate);
        let name = name.as_str().expect("gates serialize to names");
        let transition = [a, b];
        let found = rows
            .iter()
            .position(|row| row.gate == name && row.transition.unwrap_or([0, 1]) == transition);
        if let Some(pulse) = pulse {
            let updated = Calibration::from_pulse(gate, Some(transition), pulse)?;
            if let Some(index) = found {
                rows[index] = updated;
            } else {
                let key = rank(name, transition);
                let index = rows
                    .iter()
                    .position(|row| rank(&row.gate, row.transition.unwrap_or([0, 1])) > key)
                    .unwrap_or(rows.len());
                rows.insert(index, updated);
            }
        } else if let Some(index) = found {
            rows.remove(index);
        }
    }
    Ok(())
}

impl Calibration {
    /// Get the published pulse as a typed value. Required fields that are
    /// null in an older system file return `None`.
    pub fn pulse(&self) -> Option<CalibrationPulse> {
        let number = |name: &str| self.fields().get(name).and_then(Value::as_f64);
        Some(match self.gate.as_str() {
            "x" | "x90" | "y" | "y90" => CalibrationPulse::Drag(DragPulse {
                duration_ns: number("duration_ns")?,
                sigma_ns: number("sigma_ns")?,
                amplitude: number("amplitude"),
                beta_ns: number("beta_ns")?,
                phase_rad: number("phase_rad")?,
                area_rad: number("area_rad"),
            }),
            "z" | "s" | "t" => CalibrationPulse::VirtualZ(VirtualZ {
                phase_rad: number("phase_rad")?,
            }),
            "readout" => CalibrationPulse::Readout(ReadoutCalibration {
                duration_ns: number("duration_ns"),
                amplitude: number("amplitude"),
                sigma_ns: number("sigma_ns"),
                integration_ns: number("integration_ns"),
            }),
            "cz" => CalibrationPulse::FluxCZ(FluxCZ {
                duration_ns: number("duration_ns")?,
                buffer_ns: number("buffer_ns"),
                interaction_frequency_hz: number("interaction_frequency_hz"),
            }),
            _ => return None,
        })
    }

    /// Create a system calibration from published pulse settings.
    /// An omitted transition applies to levels zero and one.
    ///
    /// Returns the system reader's validation errors for an incompatible pulse,
    /// invalid transition, nonfinite value, or a DRAG pulse with both amplitude and area.
    #[doc = include_str!("../python_links/system/Calibration/from_pulse.md")]
    pub fn from_pulse(
        gate: Gate,
        transition: Option<[usize; 2]>,
        pulse: CalibrationPulse,
    ) -> Result<Self, SystemError> {
        let mut fields = match (gate, pulse) {
            (Gate::X | Gate::X90 | Gate::Y | Gate::Y90, CalibrationPulse::Drag(pulse)) => {
                pulse_fields([
                    ("duration_ns", Some(pulse.duration_ns)),
                    ("sigma_ns", Some(pulse.sigma_ns)),
                    ("amplitude", pulse.amplitude),
                    ("beta_ns", Some(pulse.beta_ns)),
                    ("phase_rad", Some(pulse.phase_rad)),
                    ("area_rad", pulse.area_rad),
                ])
            }
            (Gate::Z | Gate::S | Gate::T, CalibrationPulse::VirtualZ(pulse)) => {
                pulse_fields([("phase_rad", Some(pulse.phase_rad))])
            }
            (Gate::Readout, CalibrationPulse::Readout(pulse)) => pulse_fields([
                ("duration_ns", pulse.duration_ns),
                ("amplitude", pulse.amplitude),
                ("sigma_ns", pulse.sigma_ns),
                ("integration_ns", pulse.integration_ns),
            ]),
            (Gate::Cz, CalibrationPulse::FluxCZ(pulse)) => pulse_fields([
                ("duration_ns", Some(pulse.duration_ns)),
                ("buffer_ns", pulse.buffer_ns),
                ("interaction_frequency_hz", pulse.interaction_frequency_hz),
            ]),
            _ => Err(pulse_problem(".gate", "does not match the pulse type")),
        }?;
        fields.insert("gate".into(), json!(gate));
        if let Some(transition) = transition {
            fields.insert("transition".into(), json!(transition));
        }
        reader::read_calibration(Value::Object(fields), gate == Gate::Cz)
    }
}

fn pulse_fields<const N: usize>(
    values: [(&str, Option<f64>); N],
) -> Result<Map<String, Value>, SystemError> {
    values
        .into_iter()
        .filter_map(|(name, value)| value.map(|value| (name, value)))
        .map(|(name, value)| {
            let number = Number::from_f64(value)
                .ok_or_else(|| pulse_problem(&format!(".{name}"), "must be a finite number"))?;
            Ok((name.into(), Value::Number(number)))
        })
        .collect()
}

fn pulse_problem(suffix: &str, message: &str) -> SystemError {
    SystemError::Definition(vec![Problem {
        path: format!("calibrations[0]{suffix}"),
        kind: ProblemKind::Invalid,
        message: message.into(),
        value: None,
        fix: None,
    }])
}
