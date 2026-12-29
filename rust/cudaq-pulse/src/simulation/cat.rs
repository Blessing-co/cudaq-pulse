// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::TAU;

use super::{CollapseEntry, ensemble::invalid};
use crate::{
    Error, Scheduled,
    system::{CatSimulation, tuning::CouplingControl},
};

/// The coupling that exchanges two photons of the storage for one in its buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoPhotonCoupling {
    /// Physical carrier ID of the storage mode.
    pub storage: i64,
    /// Physical carrier ID of the buffer mode.
    pub buffer: i64,
    /// Static strength in Hz, before any pump drive.
    pub strength_hz: f64,
    /// Change in coupling strength in Hz per unit of complex pump amplitude.
    pub pump_hz_per_amplitude: f64,
}

pub(super) fn model_couplings(
    program: &Scheduled,
    model: &CatSimulation,
    modes: &[i64],
) -> Result<(Option<Scheduled>, Vec<TwoPhotonCoupling>), Error> {
    let mut couplings = Vec::new();
    let mut calibration = Vec::new();
    for pair in &model.pairs {
        let storage = pair.storage;
        let buffer = pair.buffer;
        if !modes.contains(&storage) || !modes.contains(&buffer) {
            continue;
        }
        let strength_hz = pair.strength_hz.ok_or_else(|| {
            invalid(format!(
                "qudits {storage} and {buffer} have no measured exchange strength"
            ))
        })?;
        couplings.push(TwoPhotonCoupling {
            storage,
            buffer,
            strength_hz,
            pump_hz_per_amplitude: 0.0,
        });
        if let Some(control) = &pair.control {
            let (amplitudes, exchange) = match control {
                CouplingControl::Exchange(control) => (control.amplitudes(), control.exchange_hz()),
                CouplingControl::Table(table) => (table.amplitudes(), table.values()),
            };
            calibration.extend([
                format!("{storage}.0"),
                format!("{buffer}.0"),
                format!("{}.0", amplitudes.len()),
            ]);
            calibration.extend(
                amplitudes
                    .iter()
                    .chain(exchange)
                    .map(|value| format!("{value:.17e}")),
            );
        }
    }
    if couplings.is_empty() {
        return Ok((None, couplings));
    }
    let values = if calibration.is_empty() {
        String::new()
    } else {
        format!(": {}", calibration.join(", "))
    };
    let program = program
        .with_simulation_physics(&format!("{{qop.cat_coupling_tables = array<f64{values}>}}"))?;
    Ok((Some(program), couplings))
}

/// Construct the jump on a storage after eliminating a resonantly driven buffer.
/// The pump and buffer drive are real and constant over the interval, and the
/// buffer has no pure dephasing. `buffer_drive_rad_per_ns` is the coefficient
/// of the buffer's drive Hamiltonian, half the drive's Rabi rate.
pub fn eliminated_cat_jump(
    storage_levels: usize,
    exchange_hz: f64,
    buffer_drive_rad_per_ns: f64,
    buffer_t1_ns: f64,
) -> Result<Vec<CollapseEntry>, Error> {
    let levels = i64::try_from(storage_levels)
        .ok()
        .filter(|&levels| {
            (3..=i64::from(super::sys::CQP_CPU_PROGRAM_MAX_DIMENSION)).contains(&levels)
        })
        .ok_or_else(|| Error::InvalidSimulationInput("invalid Cat storage level count".into()))?;
    if !exchange_hz.is_finite()
        || !buffer_drive_rad_per_ns.is_finite()
        || !buffer_t1_ns.is_finite()
        || buffer_t1_ns <= 0.0
    {
        return Err(Error::InvalidSimulationInput(
            "a resonant Cat jump needs finite strengths and a positive buffer T1".into(),
        ));
    }
    let exchange = exchange_hz * TAU * 1e-9;
    if 4.0 * exchange.abs() * buffer_t1_ns > 1.0 {
        return Err(Error::InvalidSimulationInput(
            "the buffer loses photons too slowly for this pump to eliminate it".into(),
        ));
    }
    let scale = 2.0 * buffer_t1_ns.sqrt();
    let mut jump: Vec<_> = (0..levels)
        .map(|n| CollapseEntry {
            row: n,
            column: n,
            amplitude: scale * buffer_drive_rad_per_ns,
        })
        .collect();
    jump.extend((2..levels).map(|n| CollapseEntry {
        row: n - 2,
        column: n,
        amplitude: scale * exchange * ((n * (n - 1)) as f64).sqrt(),
    }));
    Ok(jump)
}
