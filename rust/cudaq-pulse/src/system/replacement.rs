// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, sync::Arc};

use serde_json::{Value, json};

use super::{
    CompileData, Coupling, PhysicalQudit, Problem, ProblemKind, QuantumSystem, ReadoutCrosstalk,
    ResidualZZ, SystemError, SystemModel, reader,
};
use crate::backends::Backend;

/// Fields to replace in a quantum system. The default keeps the source values.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemReplacement<'a> {
    /// Name of the variant.
    pub name: Option<&'a str>,
    /// Physical carriers in logical order.
    pub layout: Option<&'a [i64]>,
    /// Use all physical carriers in ascending order.
    pub default_layout: bool,
    /// Complete replacement for the physical carriers, keyed by carrier ID.
    pub qudits: Option<&'a BTreeMap<i64, PhysicalQudit>>,
    /// Complete replacement for the couplings.
    pub couplings: Option<&'a [Coupling]>,
    /// Complete replacement for the residual ZZ terms.
    pub residual_zz: Option<&'a [ResidualZZ]>,
    /// Replace the simulation model. `Some(None)` selects the generic default.
    pub model: Option<Option<&'a SystemModel>>,
    /// Source attribution of the variant.
    pub attribution: Option<&'a str>,
    /// Compiler frequency frames, `"bare"` or `"dressed"`.
    pub frames: Option<&'a str>,
    /// Complete replacement for the readout-crosstalk rows.
    pub readout_crosstalk: Option<&'a [ReadoutCrosstalk]>,
    /// Replacement control-system data. A JSON null clears the configuration.
    pub control_system: Option<&'a Value>,
    /// Program clock in gigahertz. New controls may infer it when omitted.
    pub clock_ghz: Option<f64>,
    /// Complete replacement for the MLIR gate definitions. An empty map clears them.
    pub mlir_definitions: Option<&'a BTreeMap<String, String>>,
}

impl SystemReplacement<'_> {
    fn changes_description(&self) -> bool {
        self.qudits.is_some()
            || self.couplings.is_some()
            || self.residual_zz.is_some()
            || self.model.is_some()
            || self.attribution.is_some()
            || self.frames.is_some()
            || self.readout_crosstalk.is_some()
            || self.control_system.is_some()
            || self.clock_ghz.is_some()
    }
}

impl QuantumSystem {
    /// Create a variant from this system's calibrated physical values.
    ///
    /// Physical and configuration changes produce an inline system with the
    /// source measurement already applied. A custom logical layout keeps its
    /// order unless replaced. Changing carriers updates a default layout.
    /// Gate definitions are carried forward unless a replacement map is given.
    /// When the clock changes, retained definitions are validated in that clock.
    ///
    /// ```no_run
    /// use cudaq_pulse::system::{QuantumSystem, SystemReplacement};
    ///
    /// let system = QuantumSystem::from_spec("transmon_surface17")?;
    /// let mut qudits = system.qudits().clone();
    /// let carrier = qudits.get_mut(&0).unwrap();
    /// *carrier = carrier.replace(
    ///     &serde_json::Map::from_iter([("frequency_hz".into(), 4.8e9.into())]),
    ///     &[],
    /// )?;
    /// let variant = system.replace(SystemReplacement {
    ///     qudits: Some(&qudits),
    ///     ..SystemReplacement::default()
    /// })?;
    /// # Ok::<(), cudaq_pulse::system::SystemError>(())
    /// ```
    #[doc = include_str!("../python_links/system/QuantumSystem/replace.md")]
    pub fn replace(&self, changes: SystemReplacement<'_>) -> Result<Self, SystemError> {
        self.replace_resolving_backends(changes, &|_, _| false)
    }

    /// Create a variant that can also bind the supplied backend instances.
    ///
    /// Controller backend records must match the name and ID of an instance
    /// or a binding already checked when the source system was loaded.
    pub fn replace_with_backends<B: Backend>(
        &self,
        changes: SystemReplacement<'_>,
        backends: &[&B],
    ) -> Result<Self, SystemError> {
        self.replace_resolving_backends(changes, &|name, id| {
            backends
                .iter()
                .any(|backend| backend.name() == name && backend.backend_id() == Some(id))
        })
    }

    fn replace_resolving_backends(
        &self,
        changes: SystemReplacement<'_>,
        backend_given: &dyn Fn(&str, &str) -> bool,
    ) -> Result<Self, SystemError> {
        if changes.layout.is_some() && changes.default_layout {
            return Err(SystemError::definition_with_message(
                "QuantumSystem.replace(): choose a layout or the default layout",
                Vec::new(),
            ));
        }
        if changes.changes_description() {
            return self.replace_description(changes, backend_given);
        }

        let default = changes
            .default_layout
            .then(|| self.qudits.keys().copied().collect::<Vec<_>>());
        let layout = if changes.default_layout {
            default.as_deref()
        } else {
            changes.layout
        };
        if let Some(definitions) = changes.mlir_definitions {
            let mut variant = if changes.name.is_none() && layout.is_none() {
                self.clone()
            } else {
                self.replace_name_layout(changes.name, layout)?
            };
            variant.replace_mlir_definitions(definitions.clone())?;
            variant.reference_definitions = true;
            return Ok(variant);
        }
        self.replace_name_layout(changes.name, layout)
    }

    fn replace_description(
        &self,
        changes: SystemReplacement<'_>,
        backend_given: &dyn Fn(&str, &str) -> bool,
    ) -> Result<Self, SystemError> {
        let cooked = self.replace_name_layout(changes.name, None)?;
        let mut document = cooked.as_dict();
        let fields = document.as_object_mut().expect("inline system document");
        fields.remove("calibrations");
        let default_layout = self.layout.iter().copied().eq(self.qudits.keys().copied());
        if let Some(layout) = changes.layout {
            fields.insert("layout".into(), json!(layout));
        } else if changes.default_layout || (default_layout && changes.qudits.is_some()) {
            fields.remove("layout");
        }

        if let Some(qudits) = changes.qudits {
            let problems = qudit_index_problems(qudits);
            if !problems.is_empty() {
                return Err(self.replacement_problems(changes, SystemError::Definition(problems)));
            }
            fields.insert(
                "qudits".into(),
                Value::Array(qudits.values().map(PhysicalQudit::as_value).collect()),
            );
            if let Some(Value::Array(tunings)) = fields.get_mut("tunings") {
                tunings.retain(|tuning| {
                    tuning["qudit"]
                        .as_i64()
                        .is_some_and(|id| qudits.contains_key(&id))
                });
            }
        }
        if let Some(couplings) = changes.couplings {
            fields.insert(
                "couplings".into(),
                Value::Array(couplings.iter().map(Coupling::as_value).collect()),
            );
            for field in ["controls", "interactions"] {
                if let Some(Value::Array(rows)) = fields.get_mut(field) {
                    rows.retain(|row| {
                        let Some(pair) = row["qudits"].as_array() else {
                            return false;
                        };
                        let [Some(first), Some(second)] = [
                            pair.first().and_then(Value::as_i64),
                            pair.get(1).and_then(Value::as_i64),
                        ] else {
                            return false;
                        };
                        couplings.iter().any(|coupling| {
                            coupling.qudits == [first, second] || coupling.qudits == [second, first]
                        })
                    });
                }
            }
        }
        if let Some(residual_zz) = changes.residual_zz {
            fields.insert(
                "residual_zz".into(),
                Value::Array(residual_zz.iter().map(ResidualZZ::as_value).collect()),
            );
        }
        if let Some(model) = changes.model {
            fields.insert(
                "model".into(),
                model.map_or(Value::Null, SystemModel::as_value),
            );
        }
        if let Some(attribution) = changes.attribution {
            fields.insert("attribution".into(), json!(attribution));
        }
        let frames = changes
            .frames
            .unwrap_or(if self.dress { "dressed" } else { "bare" });
        fields.insert("frames".into(), json!(frames));
        if let Some(crosstalk) = changes.readout_crosstalk {
            fields.insert(
                "readout_crosstalk".into(),
                Value::Array(crosstalk.iter().map(ReadoutCrosstalk::as_value).collect()),
            );
        }
        if let Some(control) = changes.control_system {
            fields.insert("control_system".into(), control.clone());
            if changes.clock_ghz.is_none() {
                fields.remove("clock_ghz");
            }
        }
        if let Some(clock) = changes.clock_ghz {
            fields.insert("clock_ghz".into(), json!(clock));
        }

        let mut variant = reader::read_replacement(&document, self.clock_ghz, &|name, id| {
            self.has_backend_binding(name, id) || backend_given(name, id)
        })
        .map_err(|error| self.replacement_problems(changes, error))?;
        variant.source = cooked.source;
        if changes.control_system.is_none() {
            variant.controller_move_rules = self.controller_move_rules.clone();
            variant.link_order = self.link_order.clone();
        }
        if variant.qudits == self.qudits {
            variant.qudits = Arc::clone(&self.qudits);
        }
        variant.rabi_responses = self.rabi_responses.clone();
        if variant.couplings == self.couplings {
            variant.coupling_operators = self.coupling_operators.clone();
            variant.coupling_control_callbacks = self.coupling_control_callbacks.clone();
        }
        if let CompileData::Inline(spectrum) = &self.compile_data
            && self.same_spectral_inputs(&variant)
        {
            variant.compile_data = CompileData::Inline(spectrum.clone());
        }

        let definitions = match changes.mlir_definitions {
            Some(definitions) => definitions,
            None => self.mlir_definitions(),
        };
        if changes.mlir_definitions.is_some() {
            variant.replace_mlir_definitions(definitions.clone())?;
        } else {
            if variant.clock_ghz != self.clock_ghz {
                reader::check_definitions(definitions, variant.clock_ghz).map_err(|error| {
                    match error {
                        SystemError::Definition(problems) | SystemError::DefinitionWithMessage { problems, .. } =>
                            SystemError::definition_with_message(
                                format!("QuantumSystem.replace(): the program clock {} GHz does not fit the system's calibration definitions", variant.clock_ghz),
                                problems,
                            ),
                        error => error,
                    }
                })?;
            }
            variant.definitions = definitions.clone();
        }
        Ok(variant)
    }

    fn same_spectral_inputs(&self, variant: &Self) -> bool {
        self.model == variant.model
            && self.dress == variant.dress
            && self
                .qudits
                .iter()
                .map(|(&id, qudit)| (id, qudit.frequency, qudit.anharmonicity_hz))
                .eq(variant
                    .qudits
                    .iter()
                    .map(|(&id, qudit)| (id, qudit.frequency, qudit.anharmonicity_hz)))
            && self
                .exchange_couplings(&self.couplings)
                .map(|row| (row.qudits, row.strength_hz))
                .eq(variant
                    .exchange_couplings(&variant.couplings)
                    .map(|row| (row.qudits, row.strength_hz)))
    }

    fn has_backend_binding(&self, name: &str, id: &str) -> bool {
        self.control_system
            .as_ref()
            .and_then(|control| control["controllers"].as_array())
            .into_iter()
            .flatten()
            .any(|controller| {
                controller["backend"]["name"].as_str() == Some(name)
                    && controller["backend"]["id"].as_str() == Some(id)
            })
    }

    fn replacement_problems(
        &self,
        changes: SystemReplacement<'_>,
        error: SystemError,
    ) -> SystemError {
        let Some(qudits) = changes.qudits.filter(|qudits| {
            changes.couplings.is_none()
                && qudits.len() < self.qudits.len()
                && qudits.keys().all(|id| self.qudits.contains_key(id))
        }) else {
            return error;
        };
        let SystemError::Definition(problems) = error else {
            return error;
        };
        let names = qudits
            .keys()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let edits = qudits
            .keys()
            .map(|id| format!("{id}: ..."))
            .collect::<Vec<_>>()
            .join(", ");
        let cause = format!(
            "QuantumSystem.replace(qudits=...) takes every qudit, and got {} of {} ({names}); to change some, pass qudits={{**qs.physical_qudits, {edits}}}, or pass couplings= too for a smaller system",
            qudits.len(),
            self.qudits.len(),
        );
        SystemError::definition_with_message(cause, problems)
    }
}

fn qudit_index_problems(qudits: &BTreeMap<i64, PhysicalQudit>) -> Vec<Problem> {
    qudits
        .iter()
        .filter_map(|(&key, qudit)| {
            let index = qudit.index;
            let (message, fix) = if index < 0 {
                (
                    format!("{index} is not a qudit index, an int 0 or more"),
                    "give each qudit its index as an int, 0 or more",
                )
            } else if index != key {
                (
                    format!("{index} does not match the qudit's key, {key}"),
                    "key each qudit by its own index",
                )
            } else {
                return None;
            };
            Some(Problem {
                path: format!("qudits[{key}].index"),
                kind: ProblemKind::Invalid,
                message,
                value: Some(json!(index)),
                fix: Some(fix.into()),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::InlineSpectrum;

    #[test]
    fn a_replacement_reuses_or_defers_spectral_preparation() {
        let original = QuantumSystem::from_dict(&json!({
            "name": "two oscillators",
            "qudits": [
                {"index": 0, "frequency_hz": 5e9, "t1_us": 0, "t2_star_us": 0},
                {"index": 1, "frequency_hz": 5.1e9, "t1_us": 0, "t2_star_us": 0},
            ],
            "couplings": [{"qudits": [0, 1], "strength_hz": 10e6}],
            "model": {"kind": "oscillator"},
        }))
        .unwrap();
        let unchanged = original
            .replace(SystemReplacement {
                attribution: Some("new source"),
                ..SystemReplacement::default()
            })
            .unwrap();
        let CompileData::Inline(InlineSpectrum::Prepared(original_spectrum)) =
            &original.compile_data
        else {
            panic!("reading an ordinary document prepares its spectrum");
        };
        let CompileData::Inline(InlineSpectrum::Prepared(unchanged_spectrum)) =
            &unchanged.compile_data
        else {
            panic!("metadata-only changes reuse the prepared spectrum");
        };
        assert!(Arc::ptr_eq(original_spectrum, unchanged_spectrum));

        let physical = original
            .replace(SystemReplacement {
                couplings: Some(&[Coupling {
                    strength_hz: Some(20e6),
                    ..original.couplings[0].clone()
                }]),
                ..SystemReplacement::default()
            })
            .unwrap();
        let CompileData::Inline(InlineSpectrum::Deferred(spectrum)) = &physical.compile_data else {
            panic!("coupling changes defer the spectrum");
        };
        assert!(spectrum.get().is_none());
        assert_eq!(physical.qudit_freq(), original.qudit_freq());
        assert_eq!(physical.as_dict()["couplings"][0]["strength_hz"], 20e6);
        assert!(spectrum.get().is_none());
        let another = physical
            .replace(SystemReplacement {
                attribution: Some("another source"),
                ..SystemReplacement::default()
            })
            .unwrap();
        let CompileData::Inline(InlineSpectrum::Deferred(another_spectrum)) = &another.compile_data
        else {
            panic!("metadata changes reuse the deferred spectrum");
        };
        assert!(Arc::ptr_eq(spectrum, another_spectrum));
        let frequency = physical.carrier_frequency(0).unwrap();
        assert_ne!(Some(frequency), original.carrier_frequency(0));
        assert!(spectrum.get().is_some());
        assert_eq!(another.carrier_frequency(0), Some(frequency));
    }
}
