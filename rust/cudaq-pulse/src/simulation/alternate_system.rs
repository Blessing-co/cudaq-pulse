// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{CpuProgramOptions, ensemble::invalid};
use crate::{
    Error, Target,
    system::{QuantumSystem, ResidualZZ},
};

pub(super) fn target(
    system: &QuantumSystem,
    compiled_target: &Target,
    scheduled_carriers: &[i64],
) -> Result<Target, Error> {
    let missing: Vec<_> = scheduled_carriers
        .iter()
        .copied()
        .filter(|&carrier| system.qudit(carrier).is_none())
        .collect();
    if !missing.is_empty() {
        return Err(invalid(format!(
            "the quantum system does not define qudits {missing:?} that the program uses"
        )));
    }
    let target = system
        .target()
        .map_err(|error| invalid(error.to_string()))?;
    if compiled_target.has_own_carrier() != target.has_own_carrier()
        || compiled_target
            .simulation_frequency_reference()
            .is_some_and(|reference| target.simulation_frequency_reference() != Some(reference))
    {
        return Err(invalid(format!(
            "quantum_system={} has a different frequency_frame from the compiled program",
            system.name()
        )));
    }
    Ok(target)
}

pub(super) fn model_terms(
    system: &QuantumSystem,
    modes: &[i64],
    levels: &[i64],
    explicit: &CpuProgramOptions<'_>,
    residual_zz: &mut Vec<ResidualZZ>,
) -> Result<(), Error> {
    if system.model().kind.is_none() {
        return Err(invalid(
            "the alternate quantum system has no simulation model",
        ));
    }
    if explicit.residual_zz.is_empty() && system.model().neutral_atom().is_some() {
        residual_zz.extend(neutral_atom_interactions(system, modes, levels)?);
    }
    Ok(())
}

fn neutral_atom_interactions(
    system: &QuantumSystem,
    modes: &[i64],
    levels: &[i64],
) -> Result<Vec<ResidualZZ>, Error> {
    if modes.iter().any(|&carrier| levels[carrier as usize] != 2) {
        return Err(invalid("NeutralAtomModel simulates two levels per atom"));
    }
    if modes.len() < 2 {
        return Ok(Vec::new());
    }
    let model = system.model().neutral_atom().expect("a neutral atom model");
    let positions: Vec<_> = modes
        .iter()
        .map(|&carrier| {
            system
                .qudit(carrier)
                .and_then(|qudit| qudit.site)
                .and_then(|site| system.sites().get(site as usize))
                .ok_or_else(|| invalid(format!("neutral atom {carrier} needs a site to simulate")))
        })
        .collect::<Result<_, _>>()?;
    let mut terms = Vec::new();
    for (i, &a) in modes.iter().enumerate() {
        for (j, &b) in modes.iter().enumerate().skip(i + 1) {
            let qudits = [a.min(b), a.max(b)];
            if system
                .residual_zz()
                .iter()
                .any(|term| term.qudits == qudits && term.levels == Some([1, 1]))
            {
                return Err(invalid(format!(
                    "NeutralAtomModel adds the (1, 1) term of qudits {a} and {b} itself, from their sites"
                )));
            }
            let distance = positions[i]
                .iter()
                .zip(positions[j])
                .map(|(&left, &right)| (left - right).powi(2))
                .sum::<f64>()
                .sqrt();
            terms.push(ResidualZZ {
                qudits,
                rate_hz: model
                    .interaction_hz(distance)
                    .map_err(|error| invalid(error.to_string()))?,
                levels: Some([1, 1]),
            });
        }
    }
    Ok(terms)
}
