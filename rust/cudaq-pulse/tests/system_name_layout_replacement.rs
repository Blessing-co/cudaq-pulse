// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use cudaq_pulse::{
    BuildResult, CompileOptions, StoredGate, kernel,
    system::{QuantumSystem, Register, RegisterCompileError, SystemReplacement},
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Fixture {
    spec: String,
    name: String,
    layout: Vec<i64>,
    source: String,
    original_layout: Vec<i64>,
    original_calibrated: bool,
    frequencies_hz: Vec<f64>,
    drives: Vec<(i64, i64)>,
    layout_problems: Vec<Vec<Value>>,
    empty_name: String,
}

#[kernel]
fn play(gate: &StoredGate) -> BuildResult<()> {
    let first = runtime_qudit(0)?;
    let second = runtime_qudit(1)?;
    call_gate(gate, &[first], &[])?;
    let mut line = drive_line(&second)?;
    drive(&mut line, square(60, 0.15)?)
}

#[test]
fn variant_layout_binds_callers_and_keeps_calibrations_like_python()
-> Result<(), Box<dyn std::error::Error>> {
    let fixtures: Vec<Fixture> = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/system_name_layout_replacement.json"
    ))?;
    let calibration: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/calibration.json"
    ))?;
    let definitions = QuantumSystem::from_dict(&calibration)?
        .mlir_definitions()
        .clone();
    for expected in fixtures {
        let mut original = QuantumSystem::from_spec(&expected.spec)?;
        original.replace_mlir_definitions(definitions.clone())?;
        let original_target = original.target()?.canonical_json();
        let variant = original.replace(SystemReplacement {
            name: Some(&expected.name),
            layout: Some(&expected.layout),
            ..SystemReplacement::default()
        })?;
        assert_eq!(variant.name(), expected.name);
        assert_eq!(variant.layout(), expected.layout);
        assert_eq!(variant.source(), expected.source);
        assert_eq!(variant.qudit_freq(), expected.frequencies_hz);
        assert!(variant.measurement_calibration().is_none());
        assert_eq!(variant.mlir_definitions(), &definitions);
        let target = variant.target()?;
        assert_eq!(target.layout(), expected.layout);
        assert_eq!(target.calibration_definitions(), &definitions);
        assert_eq!(original.target()?.canonical_json(), original_target);
        assert!(std::ptr::eq(variant.qudits(), original.qudits()));
        assert_eq!(original.name(), expected.spec);
        assert_eq!(original.layout(), expected.original_layout);
        assert_eq!(
            original.measurement_calibration().is_some(),
            expected.original_calibrated
        );

        let saved = variant.as_dict();
        assert_eq!(saved["calibrations"], calibration["calibrations"]);
        assert!(saved.get("calibration").is_none() && saved.get("measurement_run").is_none());
        assert!(saved["qudits"].is_array());
        let target_document: Value = serde_json::from_str(&target.canonical_json())?;
        let original_document: Value = serde_json::from_str(&original_target)?;
        assert_eq!(target_document["system_format"], saved["format"]);
        for field in [
            "carrier_ids",
            "line_tones",
            "gate_calibrations",
            "control_system",
        ] {
            assert_eq!(target_document[field], original_document[field], "{field}");
        }
        let round_trip = QuantumSystem::from_dict(&saved)?;
        assert_eq!(round_trip.name(), expected.name);
        assert_eq!(round_trip.layout(), expected.layout);
        assert_eq!(round_trip.mlir_definitions(), &definitions);
        assert_eq!(round_trip.qudit_freq(), expected.frequencies_hz);
        assert_eq!(round_trip.target()?.calibration_definitions(), &definitions);

        let first = variant.qudit_handle(0)?;
        let last = variant.qudit_handle(-1)?;
        assert!(std::ptr::eq(first.system(), &variant) && std::ptr::eq(last.system(), &variant));
        let register = Register::from_qudits([first, last])?;
        assert_eq!(register.carriers(), expected.layout);
        let gate = variant.gate("gate")?;
        let compiled =
            register.compile(|target| play(target, &gate), &CompileOptions::default())?;
        assert_eq!(compiled.compiled().quantum_system_name(), expected.name);
        let caller = compiled.lower(&[])?;
        assert_eq!(caller.quantum_system_name(), expected.name);
        let mut drives: Vec<_> = caller
            .detail()?
            .pulses
            .iter()
            .filter_map(|pulse| pulse.qudit.zip(pulse.duration_cycles))
            .collect();
        drives.sort_unstable();
        assert_eq!(drives, expected.drives);
        assert!(matches!(
            Register::from_qudits([first, original.qudit_handle(0)?]),
            Err(RegisterCompileError::MixedSystems { .. })
        ));

        let renamed = variant.replace(SystemReplacement {
            name: Some("again"),
            layout: None,
            ..SystemReplacement::default()
        })?;
        assert_eq!(renamed.layout(), expected.layout);
        assert_eq!(renamed.source(), format!("{}.replace()", expected.name));
        let shortened = variant.replace(SystemReplacement {
            name: None,
            layout: Some(&expected.layout[1..]),
            ..SystemReplacement::default()
        })?;
        assert_eq!(shortened.name(), expected.name);
        assert_eq!(shortened.layout(), &expected.layout[1..]);

        let repeated = [expected.layout[0], expected.layout[0], 999];
        for (bad, expected) in [repeated.as_slice(), &[]]
            .into_iter()
            .zip(expected.layout_problems)
        {
            let error = original
                .replace(SystemReplacement {
                    name: None,
                    layout: Some(bad),
                    ..SystemReplacement::default()
                })
                .err()
                .expect("invalid layouts are refused");
            let problems: Vec<_> = error
                .problems()
                .iter()
                .map(|problem| json!([problem.path, problem.value]))
                .collect();
            assert_eq!(problems, expected);
        }
        let error = original
            .replace(SystemReplacement {
                name: Some(""),
                layout: None,
                ..SystemReplacement::default()
            })
            .err()
            .expect("empty names are refused");
        assert_eq!(error.to_string(), expected.empty_name);
    }
    Ok(())
}
