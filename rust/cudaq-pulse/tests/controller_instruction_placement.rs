// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildError, BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileError, CompileOptions, ControllerLimits, Error, ErrorCode, ErrorKind, LoopMode,
    Schedule, compile, controller::check, kernel, system::QuantumSystem,
};
use serde_json::{Value, json};

#[kernel]
fn mixed(instruction_reply: &ClassicalFunction) -> BuildResult<()> {
    let mut receiver = readout_line(&qudit(0)?)?;
    let mut output = drive_line(&qudit(1)?)?;
    repeat(0..6, LoopMode::Recorded, {
        let measured = readout(&mut receiver, square(40, 0.05)?)?;
        let mut request = submit_classical(
            instruction_reply,
            &[ClassicalArgument::Measurements(&[measured])],
        )?;
        let reply = wait_classical(&mut request, None)?;
        let [ClassicalAnswer::Bit(correction)] = reply.answers.as_slice() else {
            return Err(BuildError::InvalidInput("expected a bit"));
        };
        if *correction {
            drive(&mut output, square(24, 0.1)?)?;
        }
        sync(&mut receiver, &mut output)?;
    })
}

#[kernel]
fn probed() -> BuildResult<()> {
    let mut receiver = readout_line(&qudit(0)?)?;
    let signal = probe(&mut receiver, square(48, 0.05)?)?;
    acquire(
        signal,
        square(16, 1.0)?,
        8,
        &[[0.0, 0.0, 0.002], [1.0, 0.0, 0.0]],
    )?;
    readout(&mut receiver, square(32, 0.07)?)?;
    Ok(())
}

#[kernel]
fn coupled() -> BuildResult<()> {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let mut single = coupling_line(&[a])?;
    let mut pair = coupling_line(&[b, a])?;
    drive_coupling(&mut single, square(40, 0.05)?)?;
    drive_coupling(&mut pair, square(40, -0.025)?)
}

#[test]
fn configured_instruction_limits_match_python_beyond_controller_exports() {
    let fixtures: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_instruction_placement.json"
    ))
    .unwrap();
    let mut reply = ClassicalFunction::new("instruction_reply__1", 100.0);
    reply.args = vec![ClassicalType::Bits(1)];
    reply.results = vec![ClassicalType::Bits(1)];
    for name in ["mixed", "probe", "coupling"] {
        let case = &fixtures[name];
        let lower = |less, check_program_limits| {
            let mut source = case["system"].clone();
            for (controller, count) in source["control_system"]["controllers"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .zip(case["counts"].as_array().unwrap())
            {
                controller["max_instructions"] = json!(count.as_u64().unwrap() - less);
            }
            let target = QuantumSystem::from_dict(&source).unwrap().target().unwrap();
            let kernel = match name {
                "mixed" => mixed(&target, &reply),
                "probe" => probed(&target),
                "coupling" => coupled(&target),
                _ => panic!("unknown instruction count case {name}"),
            }
            .unwrap();
            compile(
                &kernel,
                &CompileOptions {
                    schedule: Schedule::Asap,
                    passes: &[],
                    check_program_limits,
                    ..CompileOptions::default()
                },
            )?
            .lower(&[])
        };
        lower(0, true).unwrap_or_else(|error| panic!("{name}: {error}"));
        let error = lower(1, true).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ControllerLimit, "{name}: {error}");
        assert_eq!(error.error_code(), Some(ErrorCode::ControllerLimit));
        if name == "mixed" {
            assert_eq!(error.to_string(), case["display"]);
        }
        let expected: Vec<String> = serde_json::from_value(case["violations"].clone()).unwrap();
        let violations = match error {
            CompileError::Native {
                error: Error::ControlSystemLimit { violations },
                ..
            } if name == "mixed" => violations,
            CompileError::Native {
                error: Error::ControllerLimit { violations },
                ..
            } if name != "mixed" => violations,
            _ => panic!("{name}: expected controller limit diagnostics, got {error}"),
        };
        assert_eq!(violations, expected, "{name}");

        let placed = lower(1, false).unwrap();
        let report = check(&placed, None).unwrap();
        assert_eq!(report.violations, expected, "{name}");
        assert_eq!(report.violation_count, expected.len() as u64, "{name}");
        if name == "mixed" {
            assert_eq!(json!(placed.summary().unwrap().exceeded), case["exceeded"]);
        }
    }
}

#[kernel]
fn nested_readouts() -> BuildResult<()> {
    let mut a = readout_line(&qudit(0)?)?;
    let mut b = readout_line(&qudit(1)?)?;
    let mut output = drive_line(&qudit(2)?)?;
    let first = readout(&mut a, square(40, 0.05)?)?;
    let second = readout(&mut b, square(40, 0.05)?)?;
    if first {
        if second {
            drive(&mut output, square(24, 0.1)?)?;
        }
    }
    if second {
        drive(&mut output, square(16, 0.05)?)?;
    }
    Ok(())
}

#[test]
fn explicit_condition_readout_limit_matches_python() {
    let fixtures: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_instruction_placement.json"
    ))
    .unwrap();
    let case = &fixtures["condition_readouts"];
    let target = QuantumSystem::from_dict(&case["system"])
        .unwrap()
        .target()
        .unwrap();
    let placed = compile(
        &nested_readouts(&target).unwrap(),
        &CompileOptions {
            schedule: Schedule::Asap,
            passes: &[],
            ..CompileOptions::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let limited = ControllerLimits {
        max_condition_readouts: Some(1),
        ..ControllerLimits::default()
    };
    let expected: Vec<String> = serde_json::from_value(case["violations"].clone()).unwrap();
    assert_eq!(placed.check_limits(&limited).unwrap().violations, expected);
    assert_eq!(check(&placed, Some(&limited)).unwrap().violations, expected);
    let fits = ControllerLimits {
        max_condition_readouts: Some(2),
        ..limited
    };
    assert_eq!(check(&placed, Some(&fits)).unwrap().violation_count, 0);

    for (name, route) in case["routing"].as_object().unwrap() {
        let mut alternate = case["system"].clone();
        alternate["control_system"]["controllers"][0] = route["controller"].clone();
        let alternate = QuantumSystem::from_dict(&alternate).unwrap();
        let configuration = alternate
            .control_configuration()
            .unwrap()
            .controllers()
            .next()
            .unwrap();
        let limits = ControllerLimits {
            instruction_lines: Some(configuration),
            ..Default::default()
        };
        let expected: Vec<String> = serde_json::from_value(route["violations"].clone()).unwrap();
        let result = check(&placed, Some(&limits)).unwrap();
        assert_eq!(result.violations, expected, "{name}");
        assert_eq!(result.violation_count, expected.len() as u64, "{name}");
    }
}

#[kernel]
fn shared_instructions() -> BuildResult<()> {
    let mut first = drive_line(&qudit(0)?)?;
    let mut second = drive_line(&qudit(1)?)?;
    repeat(0..3, LoopMode::Recorded, {
        drive(&mut first, square(24, 0.1)?)?;
        sync(&mut first, &mut second)?;
        drive(&mut second, square(24, 0.1)?)?;
        sync(&mut first, &mut second)?;
    })?;
    Ok(())
}

#[test]
fn explicit_line_instructions_combine_parallel_outputs_like_python() {
    use cudaq_pulse::controller::Capability;

    let fixtures: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_instruction_placement.json"
    ))
    .unwrap();
    let group = &fixtures["line_instruction_overrides"];
    let target = QuantumSystem::from_dict(&group["system"])
        .unwrap()
        .target()
        .unwrap();
    let placed = compile(
        &shared_instructions(&target).unwrap(),
        &CompileOptions {
            schedule: Schedule::Asap,
            passes: &[],
            ..CompileOptions::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    for case in group["cases"].as_object().unwrap().values() {
        let mut override_system = group["system"].clone();
        override_system["control_system"]["controllers"][0] = case["controller"].clone();
        let override_system = QuantumSystem::from_dict(&override_system).unwrap();
        let configuration = override_system
            .control_configuration()
            .unwrap()
            .controllers()
            .next()
            .unwrap();
        let limits = ControllerLimits {
            instruction_lines: Some(configuration),
            supports_loops: configuration.supports_capability(Capability::Loop),
            ..ControllerLimits::default()
        };
        let expected: Vec<String> = serde_json::from_value(case["violations"].clone()).unwrap();
        assert_eq!(check(&placed, Some(&limits)).unwrap().violations, expected);
    }
    for case in group["pulse_memory"].as_object().unwrap().values() {
        let most = case["max_pulses"].as_u64().unwrap();
        let limits = ControllerLimits {
            max_pulses: Some(most),
            supports_loops: case["runs_loops"].as_bool().unwrap(),
            ..Default::default()
        };
        let expected: Vec<String> = serde_json::from_value(case["violations"].clone()).unwrap();
        assert_eq!(check(&placed, Some(&limits)).unwrap().violations, expected);
        let fits = ControllerLimits {
            max_pulses: Some(most + 1),
            ..limits
        };
        assert_eq!(check(&placed, Some(&fits)).unwrap().violation_count, 0);
    }
}

#[kernel]
fn analog_drives() -> BuildResult<()> {
    let mut first = drive_line(&qudit(0)?)?;
    let mut second = drive_line(&qudit(1)?)?;
    shift_frequency(first.tone(), 5.0e8)?;
    shift_frequency(second.tone(), 5.0e8)?;
    drive(&mut first, square(40, 0.1)?)?;
    drive(&mut second, square(40, 0.1)?)
}

#[test]
fn explicit_drive_analog_overrides_match_python() {
    let fixtures: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_instruction_placement.json"
    ))
    .unwrap();
    let case = &fixtures["drive_analog_overrides"];
    let target = QuantumSystem::from_dict(&case["system"])
        .unwrap()
        .target()
        .unwrap();
    let placed = compile(
        &analog_drives(&target).unwrap(),
        &CompileOptions {
            schedule: Schedule::Asap,
            passes: &[],
            ..CompileOptions::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    assert_eq!(check(&placed, None).unwrap().violation_count, 0);
    let mut alternate = case["system"].clone();
    alternate["control_system"]["controllers"][0] = case["controller"].clone();
    let alternate = QuantumSystem::from_dict(&alternate).unwrap();
    let configuration = alternate
        .control_configuration()
        .unwrap()
        .controllers()
        .next()
        .unwrap();
    let limits = ControllerLimits {
        analog_lines: Some(configuration),
        ..ControllerLimits::default()
    };
    let expected: Vec<String> = serde_json::from_value(case["violations"].clone()).unwrap();
    assert_eq!(placed.check_limits(&limits).unwrap().violations, expected);
    assert_eq!(check(&placed, Some(&limits)).unwrap().violations, expected);
}

#[kernel]
fn shared_capacity() -> BuildResult<()> {
    let mut first = drive_line(&qudit(0)?)?;
    let mut second = drive_line(&qudit(1)?)?;
    let mut third = drive_line(&qudit(2)?)?;
    drive(&mut first, square(32, 0.125)?)?;
    sync(&mut first, &mut second, &mut third)?;
    drive(&mut second, square(32, 0.25)?)?;
    sync(&mut first, &mut second, &mut third)?;
    drive(&mut third, gaussian(40, 0.125, 8)?)
}

#[test]
fn explicit_shared_outputs_share_shapes_and_tone_capacity_like_python() {
    let fixtures: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_instruction_placement.json"
    ))
    .unwrap();
    let group = &fixtures["shared_output_capacity"];
    let target = QuantumSystem::from_dict(&group["system"])
        .unwrap()
        .target()
        .unwrap();
    let placed = compile(
        &shared_capacity(&target).unwrap(),
        &CompileOptions {
            schedule: Schedule::Asap,
            passes: &[],
            ..CompileOptions::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    for case in group["cases"].as_object().unwrap().values() {
        let mut alternate = group["system"].clone();
        alternate["control_system"]["controllers"][0] = case["controller"].clone();
        let alternate = QuantumSystem::from_dict(&alternate).unwrap();
        let configuration = alternate
            .control_configuration()
            .unwrap()
            .controllers()
            .next()
            .unwrap();
        let limits = ControllerLimits {
            shared_output_lines: Some(configuration),
            ..ControllerLimits::default()
        };
        let expected: Vec<String> = serde_json::from_value(case["violations"].clone()).unwrap();
        let report = check(&placed, Some(&limits)).unwrap();
        assert_eq!(report.violation_count, expected.len() as u64);
        assert_eq!(report.violations, expected);
    }
}

#[kernel]
fn feedline_tones(sequential: bool) -> BuildResult<()> {
    let mut first = readout_line(&qudit(0)?)?;
    let mut second = readout_line(&qudit(1)?)?;
    let mut third = readout_line(&qudit(2)?)?;
    let mut fourth = readout_line(&qudit(3)?)?;
    readout(&mut first, square(40, 0.05)?)?;
    if sequential {
        sync(&mut first, &mut second, &mut third, &mut fourth)?;
    }
    let signal = probe(&mut second, square(40, 0.05)?)?;
    acquire(
        signal,
        square(16, 1.0)?,
        8,
        &[[0.0, 0.0, 0.002], [1.0, 0.0, 0.0]],
    )?;
    if sequential {
        sync(&mut first, &mut second, &mut third, &mut fourth)?;
    }
    readout(&mut third, square(40, 0.05)?)?;
    if sequential {
        sync(&mut first, &mut second, &mut third, &mut fourth)?;
    }
    readout(&mut fourth, square(40, 0.05)?)?;
    Ok(())
}

#[test]
fn explicit_feedline_checks_active_tones_like_python() {
    let fixtures: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_instruction_placement.json"
    ))
    .unwrap();
    let group = &fixtures["shared_output_active_tones"];
    let target = QuantumSystem::from_dict(&group["system"])
        .unwrap()
        .target()
        .unwrap();
    for (name, case) in group["cases"].as_object().unwrap() {
        let sequential = case["sequential"].as_bool().unwrap();
        let placed = compile(
            &feedline_tones(&target, sequential).unwrap(),
            &CompileOptions {
                schedule: Schedule::Asap,
                passes: &[],
                ..CompileOptions::default()
            },
        )
        .unwrap()
        .lower(&[])
        .unwrap();
        let mut alternate = group["system"].clone();
        alternate["control_system"]["controllers"][0] = case["controller"].clone();
        let alternate = QuantumSystem::from_dict(&alternate).unwrap();
        let configuration = alternate
            .control_configuration()
            .unwrap()
            .controllers()
            .next()
            .unwrap();
        let limits = ControllerLimits {
            shared_output_lines: Some(configuration),
            ..ControllerLimits::default()
        };
        let expected: Vec<String> = serde_json::from_value(case["violations"].clone()).unwrap();
        let report = placed.check_limits(&limits).unwrap();
        assert_eq!(report.violation_count, expected.len() as u64, "{name}");
        assert_eq!(report.violations, expected, "{name}");
        assert!(report.unresolved.is_empty(), "{name}");
        assert!(!report.needs_summary, "{name}");
        assert_eq!(
            check(&placed, Some(&limits)).unwrap().violations,
            expected,
            "{name}"
        );
    }
}

#[test]
fn configured_feedline_checks_active_tones_when_lowering_like_python() {
    let fixtures: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_instruction_placement.json"
    ))
    .unwrap();
    let group = &fixtures["shared_output_active_tones"];
    for (name, case) in group["cases"].as_object().unwrap() {
        let mut source = group["system"].clone();
        source["control_system"]["controllers"][0] = case["controller"].clone();
        let target = QuantumSystem::from_dict(&source).unwrap().target().unwrap();
        let kernel = feedline_tones(&target, case["sequential"].as_bool().unwrap()).unwrap();
        let lower = |check_program_limits| {
            compile(
                &kernel,
                &CompileOptions {
                    schedule: Schedule::Asap,
                    passes: &[],
                    check_program_limits,
                    ..CompileOptions::default()
                },
            )?
            .lower(&[])
        };
        let configured = &case["configured"];
        let expected: Vec<String> =
            serde_json::from_value(configured["violations"].clone()).unwrap();
        if let Some(display) = configured["display"].as_str() {
            let error = lower(true).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ControllerLimit, "{name}");
            assert_eq!(error.to_string(), display, "{name}");
        } else {
            lower(true).unwrap_or_else(|error| panic!("{name}: {error}"));
        }

        let placed = lower(false).unwrap();
        let report = check(&placed, None).unwrap();
        assert_eq!(report.violations, expected, "{name}");
        assert_eq!(report.violation_count, expected.len() as u64, "{name}");
    }
}

#[kernel]
fn measured_feedline() -> BuildResult<()> {
    let mut first = readout_line(&qudit(0)?)?;
    let mut second = readout_line(&qudit(1)?)?;
    let mut third = readout_line(&qudit(2)?)?;
    let mut trigger = readout_line(&qudit(3)?)?;
    let m = readout(&mut trigger, square(40, 0.05)?)?;
    let n = readout(&mut trigger, square(40, 0.05)?)?;
    if m {
        readout(&mut first, square(400, 0.05)?)?;
    } else {
        if n {
            readout(&mut second, square(400, 0.05)?)?;
        }
    }
    wait(&mut third, 200)?;
    readout(&mut third, square(40, 0.05)?)?;
    Ok(())
}

#[test]
fn fixed_nested_branches_share_feedline_tones_like_python() {
    let systems: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_instruction_placement.json"
    ))
    .unwrap();
    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/shared_line_branches.json"
    ))
    .unwrap();
    let dedicated = &systems["shared_output_active_tones"]["system"];
    let target = QuantumSystem::from_dict(dedicated)
        .unwrap()
        .target()
        .unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };
    let placed = compile(&measured_feedline(&target).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    for (tones, expected) in expected["checked"].as_object().unwrap() {
        let mut source = dedicated.clone();
        source["control_system"]["controllers"][0]["readout_lines"] = json!([{"qudits": [0, 1, 2], "max_concurrent_tones": tones.parse::<u64>().unwrap()}, 3]);
        let alternate = QuantumSystem::from_dict(&source).unwrap();
        let configuration = alternate
            .control_configuration()
            .unwrap()
            .controllers()
            .next()
            .unwrap();
        let expected: Vec<String> = serde_json::from_value(expected.clone()).unwrap();
        let report = placed
            .check_limits(&ControllerLimits {
                shared_output_lines: Some(configuration),
                ..ControllerLimits::default()
            })
            .unwrap();
        assert_eq!(report.violations, expected, "{tones}");
        assert_eq!(report.violation_count, expected.len() as u64, "{tones}");
        assert!(report.unresolved.is_empty(), "{tones}");
        assert!(!report.needs_summary, "{tones}");

        let configured = alternate.target().unwrap();
        let built = measured_feedline(&configured).unwrap();
        let checked = compile(&built, &options).and_then(|compiled| compiled.lower(&[]));
        if expected.is_empty() {
            assert!(checked.is_ok(), "{checked:?}");
        } else {
            let error = checked.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ControllerLimit);
            let rendered = error.to_string();
            assert!(rendered.contains(&expected[0]), "{rendered}");
        }
    }
}
