// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use cudaq_pulse::{
    BuildResult, CompileOptions, Expr, Schedule, StoredGate, Target, compile, kernel,
    system::{
        MeasurementCalibration, QuantumSystem, Surface17Calibration,
        transmon::{CZ_LAYERS, transmon_surface17_flux_cz},
        transmon_surface17,
    },
};
use serde_json::{Value, json};

#[test]
fn surface17_factory_selects_shipped_or_published_values() -> Result<(), Box<dyn std::error::Error>>
{
    let shipped = transmon_surface17(Surface17Calibration::default())?;
    let reference = include_str!("../../../tests/parity/targets/transmon_surface17.json");
    assert_eq!(shipped.target()?.canonical_json(), reference);
    let calibration = shipped.measurement_calibration().unwrap();
    let runs: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/registered_calibrations.json"
    ))?;
    assert_eq!(calibration.name(), "transmon_surface17");
    assert_eq!(
        Some(calibration.measurement_run()),
        runs[calibration.name()]["default_run"].as_str()
    );
    for run in runs[calibration.name()]["runs"].as_array().unwrap() {
        let run = run.as_str().unwrap();
        let selection = MeasurementCalibration::load(None, Some(run))?;
        let system = transmon_surface17(Surface17Calibration::Measurement(&selection))?;
        assert_eq!(
            system.measurement_calibration().unwrap().measurement_run(),
            run
        );
        assert_eq!(system.target()?.canonical_json(), reference);
    }

    let published = transmon_surface17(Surface17Calibration::Published)?;
    let mut reference: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/surface17-inline.json"
    ))?;
    reference.as_object_mut().unwrap().remove("written_by");
    assert_eq!(published.as_dict(), reference);
    assert!(published.measurement_calibration().is_none());
    assert_eq!(published.target()?.carrier_ids(), shipped.layout());
    assert_ne!(
        published.coupling(10, 3).unwrap().strength_hz,
        shipped.coupling(10, 3).unwrap().strength_hz
    );
    assert!(published.qudit(3).unwrap().gate("x", [1, 2]).is_none());
    assert!(shipped.qudit(3).unwrap().gate("x", [1, 2]).is_some());
    assert!(published.qudit_flux_tuning(3).is_none());
    assert!(shipped.qudit_flux_tuning(3).is_some());
    Ok(())
}

#[test]
fn surface17_factory_applies_a_selected_measurement() -> Result<(), Box<dyn std::error::Error>> {
    let reference: Vec<Value> = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/registered_measurement.json"
    ))?;
    let surface17 = reference
        .iter()
        .find(|item| item["source"]["name"] == "transmon_surface17")
        .unwrap();
    let data = &surface17["source"]["calibration"];
    let selected = MeasurementCalibration::from_dict(data, "surface17-lab", Some("run-b"))?;
    let system = transmon_surface17(Surface17Calibration::Measurement(&selected))?;
    let calibration = system.measurement_calibration().unwrap();
    assert_eq!(calibration.name(), "surface17-lab");
    assert_eq!(calibration.measurement_run(), "run-b");
    assert_eq!(calibration.fingerprint(), selected.fingerprint());
    let mut actual = system.as_dict();
    actual["layout"] = json!(system.layout());
    assert_eq!(actual, surface17["system"]);
    let expected = Target::from_json(surface17["target"].to_string())?;
    assert_eq!(system.target()?.canonical_json(), expected.canonical_json());

    let shipped = transmon_surface17(Surface17Calibration::Shipped)?;
    assert_eq!(system.coupling(10, 3), shipped.coupling(10, 3));
    assert_eq!(
        system.measured_charge_coupling_hz(10, 3),
        shipped.measured_charge_coupling_hz(10, 3)
    );
    let d1 = system.qudit(0).unwrap();
    assert_eq!(d1.gate("x", [0, 1]).unwrap().fields()["beta_ns"], 0.65);
    assert_eq!(
        d1.readout.as_ref().unwrap().fields()["confusion"],
        json!([[0.98, 0.02], [0.03, 0.97]])
    );
    assert!(system.qudit_flux_tuning(0).is_none());
    assert_eq!(system.qudit_flux_tuning(3), shipped.qudit_flux_tuning(3));

    let mut with_circuit = data.clone();
    with_circuit["qudits"]["D1"] = json!({
        "flux_quanta_capable": true,
        "ec": {"value": 250e6},
        "ej_max": {"value": 16e9},
        "asymmetry_d": {"value": 0.5},
        "sweet_spot_idle": "upper",
    });
    let selected =
        MeasurementCalibration::from_dict(&with_circuit, "surface17-lab", Some("run-b"))?;
    let system = transmon_surface17(Surface17Calibration::Measurement(&selected))?;
    let tuning = system.qudit_flux_tuning(0).unwrap();
    assert_eq!(tuning.ec_hz(), 250e6);
    assert_eq!(tuning.ej_max_hz(), 16e9);
    assert_eq!(tuning.asymmetry(), 0.5);
    assert_eq!(tuning.idle_flux(), 0.0);
    assert_eq!(
        tuning.source(),
        "calibration, qudits.D1: ec, ej_max, asymmetry_d, sweet_spot_idle"
    );
    assert_eq!(system.qudit_flux_tuning(3), shipped.qudit_flux_tuning(3));
    let target: Value = serde_json::from_str(&system.target()?.canonical_json())?;
    assert!(
        target["coupling_lines"]
            .as_array()
            .unwrap()
            .iter()
            .any(|line| line["qudits"] == json!([0]))
    );
    Ok(())
}

#[test]
fn surface17_calibration_selectors_use_the_published_pairs_and_definition()
-> Result<(), Box<dyn std::error::Error>> {
    #[kernel]
    fn flux_cz(gate: &StoredGate, values: &[(&str, Expr)]) -> BuildResult<()> {
        let auxiliary = qudit(10)?;
        let data = qudit(3)?;
        call_gate(gate, &[auxiliary, data], values)?;
        Ok(())
    }

    let mut system = QuantumSystem::from_spec("transmon_surface17")?;
    for layer in CZ_LAYERS {
        let mut used = BTreeSet::new();
        for [auxiliary, data] in layer {
            assert!(used.insert(auxiliary) && used.insert(data));
            assert_eq!(
                system.coupling(auxiliary, data).unwrap().qudits,
                [auxiliary, data]
            );
        }
    }

    let published: Value = serde_json::from_str(include_str!(
        "../../../examples/rust/targets/flux_cz_shipped.json"
    ))?;
    let source = transmon_surface17_flux_cz();
    assert_eq!(
        Some(source),
        published["calibration_definitions"]["cz"].as_str()
    );
    let mut definitions = system.mlir_definitions().clone();
    definitions.insert("cz".into(), source.into());
    system.replace_mlir_definitions(definitions)?;

    let target = system.target()?;
    let values = [
        ("amplitude", (-0.3015).into()),
        ("transition", (-0.2985).into()),
        ("park", 0.2003.into()),
        ("phase_aux", 0.0.into()),
        ("phase_data", 0.0.into()),
        ("plateau", 51.into()),
        ("step", 2.into()),
        ("ramp", 32.into()),
        ("buffer", 8.into()),
    ];
    let gate = system.gate("cz")?;
    let kernel = flux_cz(&target, &gate, &values)?;
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let placed = compile(&kernel, &options)?.lower(&[])?;
    assert_eq!(placed.duration_cycles()?, 185);
    assert_eq!(
        placed
            .schedule()?
            .iter()
            .filter(|event| event.operation() == Some("drive"))
            .count(),
        10,
    );
    Ok(())
}
