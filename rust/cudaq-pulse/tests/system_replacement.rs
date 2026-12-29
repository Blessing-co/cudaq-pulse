// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::backends::{Backend, BackendError, FlatProgram};
use cudaq_pulse::system::{
    Coupling, ProblemKind, QuantumSystem, ReadoutChi, ReadoutCrosstalk, ResidualZZ,
    SystemReplacement,
};
use serde_json::{Value, json};

fn fixture(source: &str) -> Value {
    serde_json::from_str(source).unwrap()
}

fn definitions() -> BTreeMap<String, String> {
    QuantumSystem::from_dict(&fixture(include_str!(
        "../../../tests/parity/systems/calibration.json"
    )))
    .unwrap()
    .mlir_definitions()
    .clone()
}

fn clocked_gate(period_fs: i64) -> BTreeMap<String, String> {
    let header = format!(
        "module attributes {{pulse.control_system = #pulse.control_system<clock_period_fs = {period_fs}>}} {{"
    );
    BTreeMap::from([(
        "gate".into(),
        definitions()["gate"].replacen("module {", &header, 1),
    )])
}

fn original() -> QuantumSystem {
    let mut original = QuantumSystem::from_dict(&fixture(include_str!(
        "../../../tests/parity/systems/readout-crosstalk.json"
    )))
    .unwrap();
    original.replace_mlir_definitions(definitions()).unwrap();
    original
}

fn expected() -> Value {
    fixture(include_str!(
        "../../../tests/parity/fixtures/system_replacement.json"
    ))
}

#[test]
fn replacement_reports_each_qudit_key_mismatch() {
    let original = original();
    let mut qudits = original.qudits().clone();
    qudits.get_mut(&0).unwrap().index = 3;
    qudits.get_mut(&1).unwrap().index = -1;
    let error = original
        .replace(SystemReplacement {
            qudits: Some(&qudits),
            ..SystemReplacement::default()
        })
        .err()
        .expect("the replacement has two invalid indices");
    let problems: Vec<_> = error
        .problems()
        .iter()
        .map(|problem| {
            assert_eq!(problem.kind, ProblemKind::Invalid);
            json!({
                "path": problem.path,
                "message": problem.message,
                "value": problem.value,
                "fix": problem.fix,
            })
        })
        .collect();
    assert_eq!(json!(problems), expected()["qudit_index_problems"]);
}

struct FixtureBackend(&'static str, &'static str);

impl Backend for FixtureBackend {
    type Artifact = ();
    type Output = ();

    fn name(&self) -> &str {
        self.0
    }

    fn backend_id(&self) -> Option<&str> {
        Some(self.1)
    }

    fn control_system(&self) -> Value {
        Value::Null
    }

    fn emit(&self, _: &FlatProgram) -> Result<(), BackendError> {
        Ok(())
    }

    fn run(&self, _: &(), _: usize) -> Result<(), BackendError> {
        Ok(())
    }
}

#[test]
fn replacement_checks_controller_backend_instances() -> Result<(), Box<dyn std::error::Error>> {
    let previous = FixtureBackend("fixture", "previous");
    let current = FixtureBackend("fixture", "current");
    let wrong_name = FixtureBackend("other", "current");
    let source = json!({
        "name": "bound system",
        "qudits": [{"index": 0, "frequency_hz": 5e9, "t1_us": 0, "t2_star_us": 0}],
        "control_system": {"controllers": [{"backend": {"name": "fixture", "id": "previous"}}]},
    });
    let original = QuantumSystem::from_dict_with_backends(&source, &[&previous])?;
    let retained = original.replace(SystemReplacement {
        attribution: Some("new attribution"),
        ..SystemReplacement::default()
    })?;
    assert!(std::ptr::eq(
        retained.controller_backend(0, &[&previous]).unwrap(),
        &previous,
    ));

    let configuration = json!({"controllers": [{
        "backend": {"name": "fixture", "id": "current"},
    }]});
    let changes = SystemReplacement {
        control_system: Some(&configuration),
        ..SystemReplacement::default()
    };
    for refused in [
        original.replace(changes),
        original.replace_with_backends(changes, &[&previous, &wrong_name]),
    ] {
        let error = refused.err().expect("the new backend has not been checked");
        let problem = &error.problems()[0];
        assert_eq!(problem.path, "control_system.controllers[0].backend");
        assert_eq!(
            problem.fix.as_deref(),
            Some("supply that backend to replace_with_backends"),
        );
    }
    let variant = original.replace_with_backends(changes, &[&wrong_name, &current])?;
    assert!(std::ptr::eq(
        variant
            .controller_backend(0, &[&previous, &current])
            .unwrap(),
        &current,
    ));
    assert!(variant.controller_backend(0, &[&previous]).is_none());

    let mut malformed = configuration;
    malformed["controllers"][0]["backend"]["extra"] = json!(true);
    let refused = original
        .replace_with_backends(
            SystemReplacement {
                control_system: Some(&malformed),
                ..SystemReplacement::default()
            },
            &[&current],
        )
        .err()
        .expect("a backend record requires exactly the name and ID");
    assert_eq!(
        refused.problems()[0].path,
        "control_system.controllers[0].backend"
    );
    Ok(())
}

#[test]
fn physical_and_configured_replacements_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let expected = expected();
    let original = original();
    let before = original.as_dict();
    let mut qudits = original.qudits().clone();
    let matched = qudits.get_mut(&0).unwrap();
    *matched = matched.replace(json!({"frequency_hz": 4.95e9}).as_object().unwrap(), &[])?;
    let variant = original.replace(SystemReplacement {
        name: Some("physical variant"),
        qudits: Some(&qudits),
        couplings: Some(&[Coupling {
            qudits: [0, 1],
            strength_hz: Some(24e6),
            calibrations: Vec::new(),
        }]),
        residual_zz: Some(&[ResidualZZ {
            qudits: [0, 2],
            rate_hz: 413e3,
            levels: None,
        }]),
        attribution: Some("replacement attribution"),
        layout: Some(&[2, 0]),
        readout_crosstalk: Some(&[ReadoutCrosstalk {
            resonator_of: 1,
            qudit: 0,
            chi_hz: ReadoutChi::Constant(-21000.0),
        }]),
        ..SystemReplacement::default()
    })?;
    let physical = &expected["physical"];
    assert_eq!(variant.source(), physical["source"].as_str().unwrap());
    assert_eq!(json!(variant.layout()), physical["layout"]);
    assert_eq!(json!(variant.qudit_freq()), physical["bare_hz"]);
    for (carrier, expected) in physical["dressed_hz"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let actual = variant.carrier_frequency(carrier as i64).unwrap();
        assert!((actual - expected.as_f64().unwrap()).abs() < 1e-3);
    }
    let saved = variant.as_dict();
    assert_eq!(saved["residual_zz"], physical["residual_zz"]);
    assert_eq!(saved["readout_crosstalk"], physical["readout_crosstalk"]);
    assert_eq!(saved["attribution"], "replacement attribution");
    assert_eq!(original.as_dict(), before);
    assert_eq!(variant.mlir_definitions(), original.mlir_definitions());
    assert_eq!(
        variant.target()?.calibration_definitions(),
        original.mlir_definitions()
    );
    assert_eq!(QuantumSystem::from_dict(&saved)?.as_dict(), saved);

    let control = json!({
        "controllers": [{"drive_lines": [0, 1, 2], "readout_lines": [1, 2], "clock_ghz": 4}],
        "max_concurrent_drives": 2,
        "max_concurrent_readouts": 1,
    });
    let configured = variant.replace(SystemReplacement {
        control_system: Some(&control),
        ..SystemReplacement::default()
    })?;
    assert_eq!(
        json!(configured.clock_ghz()),
        expected["configured"]["clock_ghz"]
    );
    assert_eq!(
        configured.as_dict()["control_system"],
        expected["configured"]["control_system"]
    );
    assert_eq!(configured.mlir_definitions(), variant.mlir_definitions());
    assert_eq!(configured.target()?.clock_ghz(), 4.0);

    let cleared = configured.replace(SystemReplacement {
        control_system: Some(&Value::Null),
        default_layout: true,
        frames: Some("bare"),
        ..SystemReplacement::default()
    })?;
    assert!(cleared.control_system().is_none());
    assert_eq!(cleared.layout(), [0, 1, 2]);
    assert_eq!(cleared.carrier_frequency(0), Some(4.95e9));
    assert_eq!(cleared.clock_ghz(), 4.0);

    let alternate = QuantumSystem::from_dict(&json!({
        "name": "oscillator model",
        "qudits": before["qudits"],
        "model": {"kind": "oscillator", "levels": {"0": 4}},
    }))?;
    let modeled = variant.replace(SystemReplacement {
        model: Some(Some(alternate.model())),
        ..SystemReplacement::default()
    })?;
    assert_eq!(modeled.as_dict()["model"], expected["modeled"]);
    let generic = modeled.replace(SystemReplacement {
        model: Some(None),
        ..SystemReplacement::default()
    })?;
    assert!(generic.as_dict()["model"].is_null());

    let incomplete = variant
        .replace(SystemReplacement {
            qudits: Some(&BTreeMap::from([(0, variant.qudit(0).unwrap().clone())])),
            ..SystemReplacement::default()
        })
        .err()
        .expect("a coupling refers to a removed carrier");
    assert!(incomplete.to_string().contains("takes every qudit"));
    let paths: Vec<_> = incomplete
        .problems()
        .iter()
        .map(|problem| problem.path.as_str())
        .collect();
    for path in expected["incomplete_qudit_paths"].as_array().unwrap() {
        assert!(paths.contains(&path.as_str().unwrap()), "{paths:?}");
    }
    Ok(())
}

#[test]
fn replacing_the_clock_checks_retained_definitions() -> Result<(), Box<dyn std::error::Error>> {
    let mut locked = original();
    let two_ghz = clocked_gate(500000);
    locked.replace_mlir_definitions(two_ghz.clone())?;
    let changes = SystemReplacement {
        clock_ghz: Some(4.0),
        ..SystemReplacement::default()
    };
    let refused = locked
        .replace(changes)
        .err()
        .expect("definition retains the old clock");
    assert!(refused.to_string().contains("does not fit"));
    let paths: Vec<_> = refused
        .problems()
        .iter()
        .map(|problem| problem.path.as_str())
        .collect();
    assert_eq!(json!(paths), expected()["clock_definition_paths"]);
    let four_ghz = clocked_gate(250000);
    let updated = locked.replace(SystemReplacement {
        mlir_definitions: Some(&four_ghz),
        ..changes
    })?;
    assert_eq!(updated.clock_ghz(), 4.0);
    assert_eq!(updated.mlir_definitions(), &four_ghz);
    assert_eq!(locked.mlir_definitions(), &two_ghz);
    let cleared = updated.replace(SystemReplacement {
        mlir_definitions: Some(&BTreeMap::new()),
        ..SystemReplacement::default()
    })?;
    assert!(cleared.as_dict().get("calibrations").is_none());
    Ok(())
}

#[test]
fn a_registered_variant_keeps_calibrated_values_without_the_measurement_reference()
-> Result<(), Box<dyn std::error::Error>> {
    let expected = expected();
    let registered = &expected["registered"];
    let original = QuantumSystem::from_spec("transmon_surface17")?.replace(SystemReplacement {
        mlir_definitions: Some(&definitions()),
        ..SystemReplacement::default()
    })?;
    let reference = original.as_dict();
    assert!(reference.get("qudits").is_none());
    assert_eq!(reference["format"], "cudaq-pulse.system/2");
    let reloaded = QuantumSystem::from_dict(&reference)?;
    assert_eq!(reloaded.mlir_definitions(), original.mlir_definitions());
    assert!(reloaded.measurement_calibration().is_some());
    let mut carriers = original.qudits().clone();
    let original_frequency = original.qudit_freq()[0];
    let changed = registered["changed_bare_hz"].as_f64().unwrap();
    let carrier = carriers.get_mut(&0).unwrap();
    *carrier = carrier.replace(json!({"frequency_hz": changed}).as_object().unwrap(), &[])?;
    let variant = original.replace(SystemReplacement {
        qudits: Some(&carriers),
        ..SystemReplacement::default()
    })?;
    assert_eq!(
        original_frequency,
        registered["original_bare_hz"].as_f64().unwrap()
    );
    assert_eq!(variant.qudit_freq()[0], changed);
    assert!(original.measurement_calibration().is_some());
    assert!(variant.measurement_calibration().is_none());
    assert!(variant.as_dict().get("calibration").is_none());
    assert_eq!(variant.mlir_definitions(), original.mlir_definitions());
    let dressed = variant.carrier_frequency(0).unwrap();
    let expected_dressed = registered["changed_dressed_hz"].as_f64().unwrap();
    assert!((dressed - expected_dressed).abs() < 1e-3);
    assert_eq!(
        variant.target()?.calibration_definitions(),
        original.mlir_definitions()
    );
    Ok(())
}
