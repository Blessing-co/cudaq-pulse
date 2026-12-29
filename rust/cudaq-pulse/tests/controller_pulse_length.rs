// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileError, CompileOptions, ControllerLimits, Definition, DefinitionLines,
    Error, ErrorCode, ErrorKind, LoopMode, Schedule, Target, compile,
    controller::{MinimumPulseViolation, check, minimum_pulse_report},
    kernel,
    system::QuantumSystem,
};
use serde_json::{Value, json};

const ORACLE: &str = include_str!("../../../tests/parity/fixtures/frontend_diagnostics.json");

#[test]
fn minimum_pulse_report_keeps_nested_counts_and_caps_diagnostics() {
    let target = Target::from_json(include_bytes!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    #[kernel]
    fn short_rounds() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let fitting = square(64, 0.1)?;
        let short = square(16, 0.1)?;
        let longer = square(32, 0.1)?;
        drive(&mut line, fitting)?;
        repeat(0..1200, LoopMode::Recorded, {
            repeat(0..1000, LoopMode::Recorded, {
                drive(&mut line, short)?;
            })?;
            drive(&mut line, longer)?;
        })
    }
    let kernel = short_rounds(&target).unwrap();
    let scheduled = compile(
        &kernel,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();

    let summary = minimum_pulse_report(&scheduled, 64, 0).unwrap();
    assert_eq!(summary.violation_count, 1_201_200);
    assert_eq!(
        summary.exceeded,
        [MinimumPulseViolation {
            controller: None,
            line: 0,
            count: 1_201_200,
            shortest_cycles: 16,
            minimum_cycles: 64,
            first_cycle: 64,
        }]
    );
    assert!(summary.diagnostics.is_empty());
    let sampled = minimum_pulse_report(&scheduled, 64, 3).unwrap();
    assert_eq!(sampled.exceeded, summary.exceeded);
    assert_eq!(sampled.violation_count, summary.violation_count);
    assert_eq!(sampled.diagnostics.len(), 3);
    for (message, cycle) in sampled.diagnostics.iter().zip([64, 80, 96]) {
        assert!(
            message.contains(&format!("the drive at {cycle} lasts 16 cycles")),
            "{message}"
        );
    }
    let allowed = minimum_pulse_report(&scheduled, 16, 1).unwrap();
    assert_eq!(allowed.violation_count, 0);
    assert!(allowed.exceeded.is_empty() && allowed.diagnostics.is_empty());
}

fn controller_target(controller_clock: f64, minimum: u64) -> Target {
    bounded_target(controller_clock, minimum, None)
}

fn bounded_target(controller_clock: f64, minimum: u64, maximum: Option<u64>) -> Target {
    QuantumSystem::from_dict(&serde_json::json!({
        "format": "cudaq-pulse.system/1",
        "name": "minimum_pulse",
        "model": {"kind": "transmon"},
        "clock_ghz": 2.0,
        "qudits": [{
            "index": 0, "frequency_hz": 5.0e9, "anharmonicity_hz": -2.0e8,
            "t1_us": 0.0, "t2_star_us": 0.0,
        }],
        "control_system": {"controllers": [{
            "clock_ghz": controller_clock, "min_pulse_cycles": minimum, "max_pulse_cycles": maximum,
        }]},
    }))
    .unwrap()
    .target()
    .unwrap()
}

#[test]
fn small_compilation_failures_keep_each_diagnostic_in_controller_cycles() {
    let target = controller_target(1.0, 16);
    #[kernel]
    fn short() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let short = square(16, 0.1)?;
        drive(&mut line, short)?;
        wait(&mut line, 8)?;
        drive(&mut line, short)
    }
    let kernel = short(&target).unwrap();
    let error = compile(&kernel, &CompileOptions::default())
        .expect_err("the controller should refuse the short pulses");
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["compile_minimum_pulse"];
    assert_eq!(error.to_string(), expected["exact_message"]);
    assert_eq!(
        error.error_code().map(ErrorCode::as_str),
        expected["code"].as_str()
    );
    assert_eq!(error.location().is_none(), expected["location"].is_null());
    assert_eq!(
        error.problems().count(),
        expected["problems"].as_array().unwrap().len()
    );
    assert!(error.controller_usage().is_none());
    assert_eq!(
        json!(error.controller_limits_exceeded().unwrap()),
        expected["exceeded"]
    );
    let CompileError::Native {
        error: Error::ControllerLimit { violations },
        ..
    } = error
    else {
        unreachable!();
    };
    assert_eq!(json!(violations.len()), expected["violation_count"]);
    assert_eq!(json!(violations), expected["violation_prefix"]);
}

#[test]
fn lowering_large_placed_loops_returns_the_bounded_summary() {
    let target = controller_target(2.0, 64);
    #[kernel]
    fn short() -> BuildResult<()> {
        let qudit = runtime_qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let short = square(16, 0.1)?;
        repeat(0..100_000, LoopMode::Recorded, {
            drive(&mut line, short)?;
        })
    }
    let kernel = short(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let error = compiled.lower_placed(&[], &[0]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["lower_minimum_pulse_rolled"];
    assert_eq!(error.to_string(), expected["exact_message"]);
    assert_eq!(
        error.error_code().map(ErrorCode::as_str),
        expected["code"].as_str()
    );
    assert_eq!(error.location().is_none(), expected["location"].is_null());
    assert_eq!(
        error.problems().count(),
        expected["problems"].as_array().unwrap().len()
    );
    assert!(error.controller_usage().is_none());
    assert_eq!(
        json!(error.controller_limits_exceeded().unwrap()),
        expected["exceeded"]
    );
    let CompileError::Native {
        error: Error::SummarizedControllerLimit { minimum_pulses, .. },
        ..
    } = error
    else {
        panic!("expected a summarized minimum-pulse error");
    };
    assert_eq!(
        json!(minimum_pulses.violation_count),
        expected["violation_count"]
    );
    assert_eq!(minimum_pulses.diagnostics.len(), 64);
    let prefix_count = expected["violation_prefix"].as_array().unwrap().len();
    assert_eq!(
        json!(minimum_pulses.diagnostics[..prefix_count]),
        expected["violation_prefix"]
    );
    let unchecked = CompileOptions {
        check_program_limits: false,
        ..CompileOptions::default()
    };
    let placed = compile(&kernel, &unchecked)
        .unwrap()
        .lower_placed(&[], &[0])
        .unwrap();
    let report = placed.check_configured_limits().unwrap();
    assert_eq!(report.violation_count, minimum_pulses.violation_count);
    assert_eq!(report.violations, minimum_pulses.diagnostics);
    let limits = ControllerLimits {
        min_pulse_cycles: 64,
        ..ControllerLimits::default()
    };
    let explicit = placed.check_limits(&limits).unwrap();
    assert_eq!(explicit.violation_count, minimum_pulses.violation_count);
    assert_eq!(explicit.violations, minimum_pulses.diagnostics);
    let explicit = check(&placed, Some(&limits)).unwrap();
    assert_eq!(explicit.violation_count, minimum_pulses.violation_count);
    assert_eq!(explicit.violations, minimum_pulses.diagnostics);
    let fits = ControllerLimits {
        min_pulse_cycles: 16,
        ..limits
    };
    assert_eq!(check(&placed, Some(&fits)).unwrap().violation_count, 0);
}

#[test]
fn minimum_length_uses_the_bound_of_each_lines_controller() {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("../../../docs/rust/targets/isa_limits.json")).unwrap();
    let mut document = cases["clocked"].clone();
    let controllers = document["control_system"]["controllers"]
        .as_array_mut()
        .unwrap();
    controllers[0]["limits"]["min_pulse_cycles"] = serde_json::json!(8);
    controllers[1]["limits"]["min_pulse_cycles"] = serde_json::json!(16);
    let target = Target::from_json(document.to_string()).unwrap();
    #[kernel]
    fn two_controllers() -> BuildResult<()> {
        let a = qudit(0)?;
        let b = qudit(2)?;
        let mut left = drive_line(&a)?;
        let mut right = drive_line(&b)?;
        let pulse = square(8, 0.1)?;
        drive(&mut left, pulse)?;
        drive(&mut right, pulse)
    }
    let kernel = two_controllers(&target).unwrap();
    let Err(CompileError::Native {
        error: Error::ControlSystemLimit { violations },
        ..
    }) = compile(&kernel, &CompileOptions::default())
    else {
        panic!("the second controller should refuse the shorter pulse");
    };
    assert_eq!(violations.len(), 1);
    assert!(violations[0].starts_with("controllers[1] (toy.sequencer): line 1 (drive of qudit 2)"));
    assert!(violations[0].contains("lasts 8 cycles; the controller plays none shorter than 16"));
}

#[test]
fn minimum_length_checks_pulses_from_calibration_definitions() {
    let controller = controller_target(2.0, 64);
    let mut document: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/calibration.target.json"
    ))
    .unwrap();
    let limits: serde_json::Value = serde_json::from_str(&controller.canonical_json()).unwrap();
    document["control_system"] = limits["control_system"].clone();
    let target = Target::from_json(document.to_string()).unwrap();
    let definition = Definition {
        name: "gate",
        value_types: &[],
        qudit_lines: &[DefinitionLines {
            drive: true,
            readout: false,
        }],
        coupling_lines: &[],
        measurements: 0,
        readouts: 0,
    };
    #[kernel]
    fn short_gate(definition: &Definition<'_>) -> BuildResult<()> {
        let carrier = qudit(0)?;
        call(definition, &[carrier], &[])?;
        Ok(())
    }
    let kernel = short_gate(&target, &definition).unwrap();
    let error = compile(&kernel, &CompileOptions::default())
        .expect_err("the controller should refuse the calibrated pulse");
    assert_eq!(error.kind(), ErrorKind::ControllerLimit, "{error}");
    assert!(
        error.to_string().contains("the drive at 0 lasts 40 cycles"),
        "{error}"
    );
}

#[kernel]
fn bounded_pulses() -> BuildResult<()> {
    let carrier = qudit(0)?;
    let mut d = drive_line(&carrier)?;
    let mut r = readout_line(&carrier)?;
    drive(&mut d, square(8, 0.1)?)?;
    sync(&mut d, &mut r)?;
    readout(&mut r, square(100, 0.05)?)?;
    sync(&mut d, &mut r)?;
    drive(&mut d, square(8, 0.1)?)
}

#[test]
fn both_pulse_bounds_match_python_in_program_and_controller_cycles() {
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["pulse_length_bounds"];
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..Default::default()
    };
    let target = controller_target(2.0, 0);
    let placed = compile(&bounded_pulses(&target).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let explicit = ControllerLimits {
        min_pulse_cycles: 16,
        max_pulse_cycles: Some(16),
        ..Default::default()
    };
    let report = check(&placed, Some(&explicit)).unwrap();
    assert_eq!(json!(report.violations), expected["explicit"]);
    assert_eq!(report.violation_count, 3);
    let fits = ControllerLimits {
        max_pulse_cycles: Some(100),
        ..Default::default()
    };
    assert_eq!(check(&placed, Some(&fits)).unwrap().violation_count, 0);

    let target = bounded_target(1.0, 8, Some(8));
    let recorded = bounded_pulses(&target).unwrap();
    let result = compile(&recorded, &options).and_then(|compiled| compiled.lower(&[]));
    let Err(CompileError::Native {
        error: Error::ControllerLimit { violations },
        ..
    }) = result
    else {
        panic!("expected three controller-clock pulse-length violations");
    };
    assert_eq!(json!(violations), expected["configured"]);
}

#[test]
fn maximum_pulse_report_keeps_the_full_count_of_a_rolled_loop() {
    #[kernel]
    fn long_rounds() -> BuildResult<()> {
        let mut line = drive_line(&qudit(0)?)?;
        repeat(0..100_000, LoopMode::Recorded, {
            drive(&mut line, square(16, 0.1)?)?;
        })?;
        Ok(())
    }
    let target = bounded_target(2.0, 0, Some(15));
    let recorded = long_rounds(&target).unwrap();
    let options = CompileOptions {
        check_program_limits: false,
        ..Default::default()
    };
    let compiled = compile(&recorded, &options).unwrap();
    let placed = compiled.lower(&[]).unwrap();
    let report = placed.check_configured_limits().unwrap();
    assert_eq!(report.violation_count, 100_000);
    assert_eq!(report.violations.len(), 64);
    let exceeded = json!(compiled.summary(&[]).unwrap().exceeded);
    assert_eq!(exceeded[0]["limit"], "max_pulse_cycles");
    assert_eq!(exceeded[0]["count"], 100_000);
    assert_eq!(exceeded[0]["value"], 16);
    let explicit = ControllerLimits {
        max_pulse_cycles: Some(15),
        ..Default::default()
    };
    let explicit = check(&placed, Some(&explicit)).unwrap();
    assert_eq!(explicit.violation_count, report.violation_count);
    assert_eq!(explicit.violations, report.violations);
}
