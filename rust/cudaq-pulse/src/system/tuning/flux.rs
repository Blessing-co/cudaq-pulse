// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use super::{TuningError, circuit::validated_circuit, write_source};
use crate::{
    formatting::PythonFloat,
    system::{dressing, measurement::Circuit},
};

/// Flux tuning from the circuit parameters of an asymmetric-SQUID transmon.
#[doc = include_str!("../../python_links/system/tuning/FluxTuning.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct FluxTuning {
    circuit: Circuit,
    idle_flux: f64,
    source: String,
}

impl FluxTuning {
    /// Validate the circuit and its idle point between the two sweet spots.
    #[doc = include_str!("../../python_links/system/tuning/FluxTuning/new.md")]
    pub fn new(
        ec_hz: f64,
        ej_max_hz: f64,
        asymmetry: f64,
        idle_flux: f64,
        source: impl Into<String>,
    ) -> Result<Self, TuningError> {
        let circuit = validated_circuit(ec_hz, ej_max_hz, asymmetry)?;
        if !(0.0..=0.5).contains(&idle_flux) {
            return Err(TuningError::InvalidFluxParameter("idle_flux"));
        }
        Ok(Self {
            circuit,
            idle_flux,
            source: source.into(),
        })
    }

    /// Charging energy in hertz.
    #[doc = include_str!("../../python_links/system/tuning/FluxTuning/ec_hz.md")]
    pub fn ec_hz(&self) -> f64 {
        self.circuit.ec_hz
    }

    /// Largest Josephson energy in hertz.
    #[doc = include_str!("../../python_links/system/tuning/FluxTuning/ej_max_hz.md")]
    pub fn ej_max_hz(&self) -> f64 {
        self.circuit.ej_max_hz
    }

    /// Asymmetry of the two Josephson junctions.
    #[doc = include_str!("../../python_links/system/tuning/FluxTuning/asymmetry.md")]
    pub fn asymmetry(&self) -> f64 {
        self.circuit.asymmetry
    }

    /// Idle flux in flux quanta.
    #[doc = include_str!("../../python_links/system/tuning/FluxTuning/idle_flux.md")]
    pub fn idle_flux(&self) -> f64 {
        self.idle_flux
    }

    /// Provenance of the measured circuit parameters.
    #[doc = include_str!("../../python_links/system/tuning/FluxTuning/source.md")]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Compute the transition frequency and anharmonicity in hertz at an offset from idle.
    pub fn at(&self, amplitude: f64) -> Result<(f64, f64), TuningError> {
        let flux = self.flux_at(amplitude)?;
        dressing::transmon_tuning(self.ec_hz(), self.circuit.josephson_energy(flux))
            .map_err(|error| TuningError::Spectrum(error.to_string()))
    }

    /// Compute the 0–1 transition frequency at a signed offset from idle.
    #[doc = include_str!("../../python_links/system/tuning/FluxTuning/frequency_at.md")]
    pub fn frequency_at(&self, amplitude: f64) -> Result<f64, TuningError> {
        let flux = self.flux_at(amplitude)?;
        self.circuit
            .raw_transition(flux)
            .map(|row| row.0)
            .map_err(|error| TuningError::Spectrum(error.to_string()))
    }

    /// Compute E12 minus E01 at a signed offset from idle.
    #[doc = include_str!("../../python_links/system/tuning/FluxTuning/anharmonicity_at.md")]
    pub fn anharmonicity_at(&self, amplitude: f64) -> Result<f64, TuningError> {
        self.at(amplitude).map(|row| row.1)
    }

    /// Solve for the offset from idle on the branch between the two sweet spots.
    #[doc = include_str!("../../python_links/system/tuning/FluxTuning/amplitude_for.md")]
    pub fn amplitude_for(&self, frequency_hz: f64) -> Result<f64, TuningError> {
        self.circuit
            .invert_frequency(frequency_hz)
            .map_err(|error| TuningError::Spectrum(error.to_string()))?
            .map(|flux| flux - self.idle_flux)
            .ok_or(TuningError::FrequencyOutsideRange(frequency_hz))
    }

    fn flux_at(&self, amplitude: f64) -> Result<f64, TuningError> {
        if !amplitude.is_finite() {
            return Err(TuningError::InvalidFluxParameter("amplitude"));
        }
        Ok(self.idle_flux + amplitude)
    }
}

impl fmt::Display for FluxTuning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "FluxTuning(ec_hz={}, ej_max_hz={}, asymmetry={}, idle_flux={}",
            PythonFloat(self.ec_hz()),
            PythonFloat(self.ej_max_hz()),
            PythonFloat(self.asymmetry()),
            PythonFloat(self.idle_flux())
        )?;
        write_source(f, self.source())
    }
}
