// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use super::{Reader, pair};
use crate::{
    formatting::{PythonFloat, PythonString},
    system::{
        Coupling, PhysicalQudit, ProblemKind, QuantumSystem,
        tuning::{
            CouplingControl, ExchangeControl, FluxTuning, QuditTuning, SystemCurves, Table,
            TuningError,
        },
    },
};

impl Reader {
    pub(super) fn charge_couplings(
        &mut self,
        fields: &Map<String, Value>,
        system: &mut QuantumSystem,
    ) {
        let Some(rows) = fields.get("interactions") else {
            return;
        };
        let mut seen = BTreeSet::new();
        for (index, row) in self.list(rows, "interactions").iter().enumerate() {
            let path = format!("interactions[{index}]");
            let Some(row) = self.object(row, &path) else {
                continue;
            };
            if row.get("kind").and_then(Value::as_str) != Some("charge") {
                self.invalid(
                    &format!("{path}.kind"),
                    "a system file holds interactions of kind 'charge'",
                );
                continue;
            }
            if !self.keys(row, &path, &["qudits", "kind", "charge_coupling_hz"]) {
                continue;
            }
            let Some(mut key) = row.get("qudits").and_then(pair) else {
                self.invalid(
                    &format!("{path}.qudits"),
                    "is the two qudits of a coupling, as [1, 2]",
                );
                continue;
            };
            key.sort_unstable();
            if seen.contains(&key) {
                self.invalid(&path, "is given twice");
                continue;
            }
            let Some(value) = row.get("charge_coupling_hz") else {
                self.invalid(&format!("{path}.charge_coupling_hz"), "is missing");
                continue;
            };
            seen.insert(key);
            let [a, b] = key;
            if value.is_null() && system.coupling(a, b).is_some() {
                continue;
            }
            let control_path = fields
                .get("controls")
                .and_then(Value::as_array)
                .and_then(|rows| {
                    rows.iter().position(|control| {
                        control
                            .get("qudits")
                            .and_then(pair)
                            .is_some_and(|qudits| qudits == [a, b] || qudits == [b, a])
                    })
                })
                .map_or_else(|| path.clone(), |index| format!("controls[{index}]"));
            let charge_hz = value.as_f64();
            let shown = match value {
                Value::String(text) => PythonString(text).to_string(),
                Value::Bool(true) => "True".into(),
                Value::Bool(false) => "False".into(),
                Value::Number(number) if number.is_f64() => {
                    PythonFloat(charge_hz.expect("a floating-point number")).to_string()
                }
                _ => value.to_string(),
            };
            match system.validate_charge_coupling(key, charge_hz, shown, &path, &control_path) {
                Ok(charge) => {
                    system.tuning_curves.charges.insert(key, charge);
                }
                Err(problems) => self.problems.extend(problems),
            }
        }
    }

    pub(super) fn tuning_curves(
        &mut self,
        fields: &Map<String, Value>,
        qudits: &BTreeMap<i64, PhysicalQudit>,
        couplings: &[Coupling],
    ) -> SystemCurves {
        let mut curves = SystemCurves::default();
        if let Some(rows) = fields.get("tunings") {
            for (index, row) in self.list(rows, "tunings").iter().enumerate() {
                let path = format!("tunings[{index}]");
                let Some(row) = self.object(row, &path) else {
                    continue;
                };
                let Some(carrier) = row.get("qudit").and_then(Value::as_i64) else {
                    self.invalid(&format!("{path}.qudit"), "is the index of a qudit");
                    continue;
                };
                if curves.qudits.contains_key(&carrier) {
                    self.invalid(&path, "is given twice");
                    continue;
                }
                if !qudits.contains_key(&carrier) {
                    self.invalid(
                        &path,
                        &format!("names {carrier}, which is not a qudit of the quantum system"),
                    );
                    continue;
                }
                match row.get("kind").and_then(Value::as_str) {
                    Some("table") => {
                        if let Some(CouplingControl::Table(table)) =
                            self.curve(row, &path, "qudit", false)
                        {
                            curves.qudits.insert(carrier, QuditTuning::Table(table));
                        }
                    }
                    Some("flux") => {
                        if let Some(flux) = self.flux_curve(row, &path) {
                            curves.qudits.insert(carrier, QuditTuning::Flux(flux));
                        }
                    }
                    _ => self.invalid(
                        &format!("{path}.kind"),
                        "a system file holds tunings of kind 'flux', 'table'",
                    ),
                }
            }
        }
        if let Some(rows) = fields.get("controls") {
            for (index, row) in self.list(rows, "controls").iter().enumerate() {
                let path = format!("controls[{index}]");
                let Some(row) = self.object(row, &path) else {
                    continue;
                };
                let exchange = match row.get("kind").and_then(Value::as_str) {
                    Some("table") => false,
                    Some("exchange") => true,
                    _ => {
                        self.invalid(
                            &format!("{path}.kind"),
                            "a system file holds controls of kind 'exchange', 'table'",
                        );
                        continue;
                    }
                };
                let Some(mut key) = row.get("qudits").and_then(pair) else {
                    self.invalid(
                        &format!("{path}.qudits"),
                        "is the two qudits of a coupling, as [1, 2]",
                    );
                    continue;
                };
                key.sort_unstable();
                if curves.controls.contains_key(&key) {
                    self.invalid(&path, "is given twice");
                    continue;
                }
                let [a, b] = key;
                let Some(coupling) = couplings
                    .iter()
                    .find(|row| row.qudits == key || row.qudits == [b, a])
                else {
                    self.invalid(
                        &path,
                        &format!("names ({a}, {b}), which is not a coupling of the quantum system"),
                    );
                    continue;
                };
                let Some(curve) = self.curve(row, &path, "qudits", exchange) else {
                    continue;
                };
                if let Some(strength) = coupling.strength_hz {
                    let idle = curve.exchange_at(0.0).expect("validated curve spans zero");
                    if (idle - strength).abs() > 1.0 {
                        let message = format!(
                            "gives {} Hz at amplitude 0, and the coupling's strength_hz is {}: both are its idle exchange",
                            PythonFloat(idle),
                            PythonFloat(strength)
                        );
                        self.record(
                            &path,
                            ProblemKind::Invalid,
                            &message,
                            Some("make them agree within 1 Hz"),
                        );
                    }
                }
                curves.controls.insert(key, curve);
            }
        }
        curves
    }

    fn flux_curve(&mut self, row: &Map<String, Value>, path: &str) -> Option<FluxTuning> {
        self.keys(
            row,
            path,
            &[
                "qudit",
                "kind",
                "ec_hz",
                "ej_max_hz",
                "asymmetry",
                "idle_flux",
                "source",
            ],
        );
        let ec = self.curve_number(row, path, "ec_hz")?;
        let ej_max = self.curve_number(row, path, "ej_max_hz")?;
        let asymmetry = self.curve_number(row, path, "asymmetry")?;
        let idle = self.curve_number(row, path, "idle_flux")?;
        let source = self.curve_source(row, path)?;
        match FluxTuning::new(ec, ej_max, asymmetry, idle, source) {
            Ok(flux) => Some(flux),
            Err(TuningError::InvalidFluxParameter(field)) => {
                self.invalid(
                    &format!("{path}.{field}"),
                    &format!("invalid flux tuning parameter {field}"),
                );
                None
            }
            Err(error) => {
                self.invalid(path, &error.to_string());
                None
            }
        }
    }

    fn curve_number(&mut self, row: &Map<String, Value>, path: &str, field: &str) -> Option<f64> {
        let path = format!("{path}.{field}");
        match row.get(field) {
            Some(value) => self.number(value, &path),
            None => {
                self.invalid(&path, "is missing");
                None
            }
        }
    }

    fn curve(
        &mut self,
        row: &Map<String, Value>,
        path: &str,
        key: &str,
        exchange: bool,
    ) -> Option<CouplingControl> {
        let values_field = if exchange { "exchange_hz" } else { "values" };
        let fields = [key, "kind", "amplitudes", values_field, "source", "unit"];
        self.keys(
            row,
            path,
            &fields[..if exchange {
                fields.len()
            } else {
                fields.len() - 1
            }],
        );
        let amplitudes = self.curve_samples(row, path, "amplitudes")?;
        let values = self.curve_samples(row, path, values_field)?;
        let source = self.curve_source(row, path)?;
        let value = if exchange {
            let unit = row.get("unit").and_then(Value::as_str).unwrap_or("");
            ExchangeControl::new(unit, amplitudes, values, source).map(CouplingControl::Exchange)
        } else {
            Table::new(amplitudes, values, source).map(CouplingControl::Table)
        };
        match value {
            Ok(curve) => Some(curve),
            Err(error) => {
                let (field, message) = match error {
                    TuningError::InvalidAmplitudes => {
                        ("amplitudes", "must be finite and increasing".into())
                    }
                    TuningError::MissingIdlePoint => (
                        "amplitudes",
                        "does not span the idle point, amplitude 0".into(),
                    ),
                    TuningError::MissingUnit => ("unit", "is not the name of a unit".into()),
                    other => (values_field, other.to_string()),
                };
                self.invalid(&format!("{path}.{field}"), &message);
                None
            }
        }
    }

    fn curve_source<'a>(&mut self, row: &'a Map<String, Value>, path: &str) -> Option<&'a str> {
        match row.get("source") {
            None => Some(""),
            Some(Value::String(source)) => Some(source),
            Some(_) => {
                self.invalid(&format!("{path}.source"), "must be a string");
                None
            }
        }
    }

    fn curve_samples(
        &mut self,
        row: &Map<String, Value>,
        path: &str,
        field: &str,
    ) -> Option<Vec<f64>> {
        let path = format!("{path}.{field}");
        let Some(value) = row.get(field) else {
            self.invalid(&path, "is missing");
            return None;
        };
        let samples: Option<Vec<_>> = self
            .list(value, &path)
            .iter()
            .map(|value| value.as_f64().filter(|value| value.is_finite()))
            .collect();
        if samples.is_none() {
            let message = if field == "amplitudes" {
                "must be finite and increasing"
            } else {
                "must be finite (Hz)"
            };
            self.invalid(&path, message);
        }
        samples
    }
}
