// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Calibrated gates and their published pulse data.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
#[doc = include_str!("python_links/gates/Gate.md")]
pub enum Gate {
    /// Controlled-Z on a calibrated pair of physical carriers.
    #[doc = include_str!("python_links/gates/Gate/Cz.md")]
    Cz,
    #[doc = include_str!("python_links/gates/Gate/Readout.md")]
    Readout,
    #[doc = include_str!("python_links/gates/Gate/S.md")]
    S,
    #[doc = include_str!("python_links/gates/Gate/T.md")]
    T,
    #[doc = include_str!("python_links/gates/Gate/X.md")]
    X,
    #[doc = include_str!("python_links/gates/Gate/X90.md")]
    X90,
    #[doc = include_str!("python_links/gates/Gate/Y.md")]
    Y,
    #[doc = include_str!("python_links/gates/Gate/Y90.md")]
    Y90,
    #[doc = include_str!("python_links/gates/Gate/Z.md")]
    Z,
}

impl Gate {
    pub(crate) fn default_virtual_phase(self) -> Option<f64> {
        match self {
            Self::Z => Some(std::f64::consts::PI),
            Self::S => Some(std::f64::consts::FRAC_PI_2),
            Self::T => Some(std::f64::consts::FRAC_PI_4),
            _ => None,
        }
    }
}

/// Parameters of a calibrated DRAG drive waveform.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct DragCalibration {
    /// Total pulse duration in nanoseconds.
    pub duration_ns: f64,
    /// Standard deviation of the Gaussian envelope in nanoseconds.
    pub sigma_ns: f64,
    /// Amplitude scale of the Gaussian envelope.
    pub amplitude: f64,
    /// Weight of the derivative quadrature in nanoseconds.
    pub beta_ns: f64,
    /// Drive phase of the calibrated waveform, in radians.
    pub phase_rad: f64,
    /// The unit complex rotation calculated by the target writer.
    pub phase_rotation: Option<[f64; 2]>,
}

/// Published waveform and integration settings for a calibrated readout.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[doc = include_str!("python_links/ReadoutCalibration.md")]
pub struct ReadoutCalibration {
    /// Pulse duration in nanoseconds. Recording a calibrated readout requires this value.
    #[doc = include_str!("python_links/ReadoutCalibration/duration_ns.md")]
    pub duration_ns: Option<f64>,
    /// Pulse amplitude. Recording uses an amplitude of one when this is absent.
    #[doc = include_str!("python_links/ReadoutCalibration/amplitude.md")]
    pub amplitude: Option<f64>,
    /// Standard deviation of the Gaussian edges in nanoseconds.
    /// Zero or absence selects a square envelope.
    #[doc = include_str!("python_links/ReadoutCalibration/sigma_ns.md")]
    pub sigma_ns: Option<f64>,
    /// Integration time in nanoseconds when supplied by the calibration.
    #[doc = include_str!("python_links/ReadoutCalibration/integration_ns.md")]
    pub integration_ns: Option<f64>,
}

/// Pulse or frame update published for a calibrated gate or readout.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(tag = "shape", rename_all = "snake_case")]
#[non_exhaustive]
pub enum GateCalibration {
    /// A calibrated DRAG waveform for an X or Y rotation.
    Drag(DragCalibration),
    /// Waveform and integration settings for a readout.
    Readout(ReadoutCalibration),
    /// A virtual Z rotation performed by updating the tone's phase.
    VirtualZ {
        /// Phase shift in radians.
        phase_rad: f64,
    },
}

/// A calibration that can be recorded on a drive line.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum DriveCalibration {
    /// A DRAG waveform played on the drive line's tone.
    Drag(DragCalibration),
    /// A virtual rotation that shifts the phase of the tone.
    VirtualZ {
        /// Phase shift in radians.
        phase_rad: f64,
    },
}

impl GateCalibration {
    pub(crate) fn valid_for(self, gate: Gate) -> bool {
        match (gate, self) {
            (Gate::X | Gate::X90 | Gate::Y | Gate::Y90, Self::Drag(pulse)) => {
                [
                    pulse.duration_ns,
                    pulse.sigma_ns,
                    pulse.amplitude,
                    pulse.beta_ns,
                    pulse.phase_rad,
                ]
                .into_iter()
                .all(f64::is_finite)
                    && pulse.duration_ns >= 0.0
                    && pulse.sigma_ns >= 0.0
                    && (pulse.phase_rad != 0.0) == pulse.phase_rotation.is_some()
                    && pulse.phase_rotation.is_none_or(|[real, imaginary]| {
                        let (sin, cos) = pulse.phase_rad.sin_cos();
                        // Distance from the expected unit rotation checks both phase and norm.
                        (real - cos).hypot(imaginary - sin) <= 1.0e-12
                    })
            }
            (Gate::Readout, Self::Readout(pulse)) => {
                [pulse.duration_ns, pulse.sigma_ns, pulse.integration_ns]
                    .into_iter()
                    .flatten()
                    .all(|x| x.is_finite() && x >= 0.0)
                    && pulse.amplitude.is_none_or(f64::is_finite)
            }
            (Gate::Z | Gate::S | Gate::T, Self::VirtualZ { phase_rad }) => phase_rad.is_finite(),
            _ => false,
        }
    }
}
