// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use super::{LineRole, SimulationFrequencyReference, Target};
use crate::{
    BuildError, BuildResult, CouplingPump,
    formatting::{PythonGeneral, PythonTuple},
};

impl Target {
    pub(super) fn has_same_coupling_operators(&self, other: &Self) -> bool {
        let left = self
            .simulation_interactions()
            .map(|model| model.operators.as_slice())
            .unwrap_or_default();
        let right = other
            .simulation_interactions()
            .map(|model| model.operators.as_slice())
            .unwrap_or_default();
        left.len() == right.len()
            && left.iter().zip(right).all(|(a, b)| {
                a.qudits == b.qudits
                    && Arc::ptr_eq(&a.evaluate, &b.evaluate)
                    && a.qudits.into_iter().all(|id| {
                        self.simulation_defaults(id).map(|defaults| defaults.levels)
                            == other
                                .simulation_defaults(id)
                                .map(|defaults| defaults.levels)
                    })
            })
    }

    /// Resolve the pump tone from a coupled pair's operator and drive tones.
    ///
    /// The operator is evaluated at the compile target's default truncations.
    /// Turning components must share one frequency and the same drive phase
    /// multipliers after orientation.
    pub fn coupling_pump(&self, [first, second]: [i64; 2]) -> BuildResult<CouplingPump> {
        if self
            .export_coupling_pair([first.min(second), first.max(second)])
            .is_none()
        {
            return Err(BuildError::CouplingTone(format!(
                "the compile target has no coupling line for qudits {first} and {second}"
            )));
        }
        let model = self.simulation_interactions().ok_or_else(|| {
            BuildError::CouplingTone("a coupling tone needs its quantum-system model".into())
        })?;
        let matches = |pair| pair == [first, second] || pair == [second, first];
        let carriers = |ids: [i64; 2]| -> BuildResult<[usize; 2]> {
            let levels = |id| {
                self.simulation_defaults(id)
                    .map(|defaults| defaults.levels)
                    .ok_or_else(|| {
                        BuildError::CouplingTone(format!("the compile target has no qudit {id}"))
                    })
            };
            Ok([levels(ids[0])?, levels(ids[1])?])
        };
        let pair = if let Some(operator) = model
            .operators
            .iter()
            .find(|operator| matches(operator.qudits))
        {
            let changes = operator
                .level_changes(carriers(operator.qudits)?)
                .map_err(|e| BuildError::CouplingTone(e.to_string()))?;
            (operator.qudits, changes)
        } else if let Some(cat) = model.cat.as_ref().and_then(|cat| {
            cat.pairs
                .iter()
                .find(|pair| matches([pair.storage, pair.buffer]))
        }) {
            let ids = [cat.storage, cat.buffer];
            let [storage, buffer] = carriers(ids)?;
            (
                ids,
                if storage >= 3 && buffer >= 2 {
                    vec![[-2, 1]]
                } else {
                    Vec::new()
                },
            )
        } else if let Some(coupling) = model
            .exchange
            .iter()
            .find(|coupling| matches(coupling.qudits))
        {
            (coupling.qudits, vec![[-1, 1]])
        } else {
            return Err(BuildError::CouplingTone(format!(
                "the coupling of qudits {first} and {second} has no turning operator"
            )));
        };
        let ([a, b], changes) = pair;
        let frequency = |id| {
            self.line_tones(id, LineRole::Drive)
                .and_then(|tones| tones.frequencies_hz.get(&tones.default_transition))
                .copied()
                .ok_or_else(|| {
                    BuildError::CouplingTone(format!("qudit {id} has no default drive tone"))
                })
        };
        let (fa, fb) = (frequency(a)?, frequency(b)?);
        let where_ = format!("the coupling of qudits {a} and {b}");
        let mut turning = BTreeMap::<u64, BTreeSet<[i64; 2]>>::new();
        for [p, q] in changes {
            if model.reference == SimulationFrequencyReference::SharedReference && p + q != 0 {
                return Err(BuildError::CouplingTone(format!(
                    "the operator of {where_} changes the levels by ({p}, {q}), so its tone needs the absolute carrier frequencies"
                )));
            }
            let hertz = p as f64 * fa + q as f64 * fb;
            if !hertz.is_finite() {
                return Err(BuildError::CouplingTone(format!(
                    "the operator of {where_} must turn at a finite frequency"
                )));
            }
            if hertz != 0.0 {
                let oriented = if hertz > 0.0 { [p, q] } else { [-p, -q] };
                turning
                    .entry(hertz.abs().to_bits())
                    .or_default()
                    .insert(oriented);
            }
        }
        if turning.len() > 1 {
            let frequencies: Vec<_> = turning
                .keys()
                .map(|&bits| format!("{} GHz", PythonGeneral(f64::from_bits(bits) / 1e9)))
                .collect();
            return Err(BuildError::CouplingTone(format!(
                "the operator of {where_} turns at {}; a coupling line's tone is at one frequency",
                frequencies.join(" and ")
            )));
        }
        let Some((frequency, oriented)) = turning.into_iter().next() else {
            return Err(BuildError::CouplingTone(format!(
                "the operator of {where_} does not turn in its qudits' references, so its coupling line has no tone"
            )));
        };
        if oriented.len() > 1 {
            let changes: Vec<_> = oriented
                .iter()
                .map(|change| PythonTuple(change).to_string())
                .collect();
            return Err(BuildError::CouplingTone(format!(
                "the operator of {where_} turns at one frequency through the level changes {}, which follow different drive phase changes",
                changes.join(" and ")
            )));
        }
        let [pa, pb] = oriented.into_iter().next().expect("a turning component");
        Ok(CouplingPump {
            frequency_hz: f64::from_bits(frequency),
            followers: [(a, pa), (b, pb)],
        })
    }
}
