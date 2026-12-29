// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use super::{
    BareQudit, ModelKind, PhysicalQudit, Problem, ProblemKind, QuantumSystem, SystemError,
    SystemModel,
};
use crate::system::dressing::SpectrumError;

impl SystemModel {
    /// The default transition driven by a line's own tone.
    #[doc = include_str!("../python_links/system/SystemModel/DEFAULT_TRANSITION.md")]
    pub const DEFAULT_TRANSITION: [usize; 2] = [0, 1];

    /// Build a generic, oscillator, or transmon model with per-carrier level overrides.
    /// Cat and neutral-atom models carry additional parameters in their system definitions.
    pub fn new(kind: ModelKind, levels: BTreeMap<i64, usize>) -> Result<Self, SystemError> {
        if matches!(kind, ModelKind::Cat | ModelKind::NeutralAtom) {
            return Err(invalid_model(
                "model.kind",
                "supply this model and its parameters in the system definition".into(),
            ));
        }
        for (&qudit, &count) in &levels {
            if qudit < 0 {
                return Err(invalid_model(
                    "model.levels",
                    format!("levels keys are qudit indices (ints from 0), got {qudit}"),
                ));
            }
            if count < 2 {
                return Err(invalid_model(
                    "model.levels",
                    format!("qudit {qudit} needs 2 or more levels (an int), got {count}"),
                ));
            }
        }
        Ok(Self {
            kind: Some(kind),
            levels,
            neutral_atom: None,
            cat: None,
        })
    }

    /// Return the default level count before applying per-carrier overrides.
    #[doc = include_str!("../python_links/system/SystemModel/default_levels.md")]
    pub fn default_levels(&self) -> usize {
        self.kind.unwrap_or(ModelKind::Generic).default_levels()
    }

    /// Return the bare energies in hertz from the ground level.
    #[doc = include_str!("../python_links/system/SystemModel/energies_hz.md")]
    pub fn energies_hz(
        &self,
        qudit: &PhysicalQudit,
        levels: usize,
    ) -> Result<Vec<f64>, SystemError> {
        let kind = self.kind.unwrap_or(ModelKind::Generic);
        let bare = BareQudit {
            frequency: qudit.frequency,
            anharmonicity_hz: qudit.anharmonicity_hz,
            levels,
        };
        bare.energies(kind, levels).map_err(|error| {
            let index = qudit.index;
            let message = match error {
                SpectrumError::MissingAnharmonicity => format!(
                    "qudit {index} gives no anharmonicity_hz, which a transmon of \
                     {levels} levels needs: give PhysicalQudit(..., anharmonicity_hz=...), \
                     or simulate it with two levels (TransmonModel(levels={{{index}: 2}}))"
                ),
                _ => error.to_string(),
            };
            invalid_model("model", message)
        })
    }

    /// Return all upward transition frequencies in hertz, ordered by level pair.
    /// With a carrier per transition, the values are offsets from those carriers.
    #[doc = include_str!("../python_links/system/SystemModel/transitions_hz.md")]
    pub fn transitions_hz(
        &self,
        qudit: &PhysicalQudit,
        levels: usize,
    ) -> Result<BTreeMap<[usize; 2], f64>, SystemError> {
        let energies = self.energies_hz(qudit, levels)?;
        Ok(energies
            .iter()
            .enumerate()
            .flat_map(|(lower, &start)| {
                energies
                    .iter()
                    .enumerate()
                    .skip(lower + 1)
                    .map(move |(upper, &end)| ([lower, upper], end - start))
            })
            .collect())
    }

    /// Report whether each transition has its own carrier at this level count.
    pub fn per_transition_carrier(&self, qudit: &PhysicalQudit, levels: usize) -> bool {
        BareQudit {
            frequency: qudit.frequency,
            anharmonicity_hz: qudit.anharmonicity_hz,
            levels,
        }
        .per_transition(self.kind.unwrap_or(ModelKind::Generic))
    }
}

impl QuantumSystem {
    /// Transition frequencies in hertz, as a row-major buffer and its shape.
    /// The axes are logical qudit, first level, and second level. Reversing the
    /// levels gives the same frequency. Unmodeled levels have `NaN` entries.
    #[doc = include_str!("../python_links/system/QuantumSystem/transition_frequencies_hz.md")]
    pub fn transition_frequencies_hz(&self) -> Result<(Vec<f64>, [usize; 3]), SystemError> {
        let model = self.model();
        let levels = self
            .layout()
            .iter()
            .map(|&carrier| model.levels_of(carrier))
            .max()
            .unwrap_or_else(|| model.default_levels());
        let mut values = Vec::new();
        let allocation_error = || invalid_model("qudits", "transition table is too large".into());
        let size = self
            .layout()
            .len()
            .checked_mul(levels)
            .and_then(|rows| rows.checked_mul(levels))
            .ok_or_else(allocation_error)?;
        values
            .try_reserve_exact(size)
            .map_err(|_| allocation_error())?;
        for &carrier in self.layout() {
            let energies = model.energies_hz(&self.qudits()[&carrier], model.levels_of(carrier))?;
            for first in 0..levels {
                for second in 0..levels {
                    let lower = first.min(second);
                    let upper = first.max(second);
                    let frequency = if upper < energies.len() {
                        energies[upper] - energies[lower] + 0.0
                    } else {
                        f64::NAN
                    };
                    values.push(frequency);
                }
            }
        }
        Ok((values, [self.layout().len(), levels, levels]))
    }
}

fn invalid_model(path: &str, message: String) -> SystemError {
    SystemError::Definition(vec![Problem {
        path: path.into(),
        kind: ProblemKind::Invalid,
        message,
        value: None,
        fix: None,
    }])
}
