// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileError, CompileOptions, Error, ErrorCode, ErrorKind, LoopMode,
    Param, Schedule, Target, compile, kernel,
};
use serde_json::{Value, json};

#[test]
fn a_coupling_voltage_limit_uses_every_carrier_of_the_output() {
    let mut document: Value = serde_json::from_str(include_str!(
        "../../../docs/rust/targets/coupling_lines_transmons_wired.json"
    ))
    .unwrap();
    document["coupling_lines"] = json!([
        {
            "controller": 0,
            "qudits": [14],
            "sample_rate": [1, 1],
            "limits": {"amplitude_per_volt": 1.0, "max_volts": 0.5},
        },
        {
            "controller": 0,
            "qudits": [14, 15],
            "sample_rate": [1, 2],
            "limits": {"amplitude_per_volt": -0.52, "max_volts": 0.5, "max_volts_per_ns": 0.61},
        },
    ]);
    let target = Target::from_json(document.to_string()).unwrap();
    #[kernel]
    fn two_coupling_outputs() -> BuildResult<()> {
        let q14 = qudit(14)?;
        let q15 = qudit(15)?;
        let mut flux = coupling_line(&[q14])?;
        let mut exchange = coupling_line(&[q15, q14])?;
        let drive = square(40, 0.31)?;
        drive_coupling(&mut flux, drive)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let drive = square(40, &amplitude)?;
        drive_coupling(&mut exchange, drive)
    }
    let kernel = two_coupling_outputs(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    compiled.lower(&[Argument::Float(0.2)]).unwrap();
    let error = compiled.lower(&[Argument::Float(0.31)]).unwrap_err();
    assert_eq!(
        json!(error.controller_limits_exceeded().unwrap()),
        json!([{
            "where": "controllers[0]", "limit": "max_volts", "line": 1,
            "count": 1, "value": 0.596154, "bound": 0.5, "unit": "V", "cycle": 0,
        }])
    );
    let CompileError::Native {
        error: Error::ControllerLimit { violations },
        ..
    } = error
    else {
        panic!("expected a coupling voltage limit, received {error}");
    };
    assert_eq!(
        violations,
        [
            "line 1 (coupling of qudits 14 and 15): the drive at 0 reaches 0.596154 V; the line plays at most 0.5 V (CouplingLine((14, 15)).max_volts; 0.31 at -0.52 per volt)"
        ],
    );
}

#[test]
fn coupling_voltage_walk_reports_each_overlapping_arm_execution() {
    #[kernel]
    fn overlapping_arms() -> BuildResult<()> {
        let mut coupling = coupling_line(&[qudit(0)?])?;
        let mut readout_line = readout_line(&qudit(1)?)?;
        let outcome = readout(&mut readout_line, square(32, 0.05)?)?;
        if outcome {
            repeat(0..100, LoopMode::Recorded, {
                drive_coupling(&mut coupling, square(16, 0.1)?)?;
            })?;
        } else {
            drive_coupling(&mut coupling, square(32, 0.1)?)?;
        }
        Ok(())
    }

    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/coupling_line_configuration.json"
    ))
    .unwrap();
    let case = &fixture["overlapping_arms_voltage"];
    let target = Target::from_json(case["target"].to_string()).unwrap();
    let error = compile(
        &overlapping_arms(&target).unwrap(),
        &CompileOptions {
            schedule: Schedule::Alap,
            ..CompileOptions::default()
        },
    )
    .and_then(|compiled| compiled.lower(&[]))
    .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert_eq!(
        error.error_code().map(ErrorCode::as_str),
        case["code"].as_str()
    );
    let CompileError::Native {
        error: Error::ControllerLimit { violations },
        ..
    } = error
    else {
        panic!("expected one voltage report for the coupling output");
    };
    assert_eq!(violations.len() as u64, case["count"].as_u64().unwrap());
    assert_eq!(violations[0], case["first"]);
    assert_eq!(violations[violations.len() / 2], case["middle"]);
    assert_eq!(violations.last().unwrap(), case["last"].as_str().unwrap());
}
