// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use std::collections::BTreeSet;

use cudaq_pulse::{
    BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, ControllerLimits, ErrorKind, LoopMode, Schedule, Target, compile,
    controller::check, kernel, system::QuantumSystem,
};
use serde_json::{Value, json};

fn feedline_targets() -> (Target, QuantumSystem) {
    feedline_targets_with_capacity(1)
}

fn feedline_targets_with_capacity(tones: u64) -> (Target, QuantumSystem) {
    let systems: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_instruction_placement.json"
    ))
    .unwrap();
    let dedicated = &systems["shared_output_active_tones"]["system"];
    let target = QuantumSystem::from_dict(dedicated)
        .unwrap()
        .target()
        .unwrap();
    let mut shared = dedicated.clone();
    shared["control_system"]["controllers"][0]["readout_lines"] =
        json!([{"qudits": [0, 2], "max_concurrent_tones": tones}, 1, 3]);
    let shared = QuantumSystem::from_dict(&shared).unwrap();
    (target, shared)
}

#[kernel]
fn rolled_readouts(share_arm: bool, trips: i64) -> BuildResult<()> {
    let mut feed = readout_line(&qudit(0)?)?;
    let mut trigger = readout_line(&qudit(1)?)?;
    let mut other = readout_line(&qudit(2)?)?;
    let outcome = readout(&mut trigger, square(100, 0.05)?)?;
    sync(&mut feed, &mut other)?;
    if outcome {
        readout(&mut other, square(4000, 0.05)?)?;
    } else {
        if share_arm {
            readout(&mut other, square(4000, 0.05)?)?;
        }
        repeat(0..trips, LoopMode::Recorded, {
            readout(&mut feed, square(100, 0.05)?)?;
        })?;
    }
    Ok(())
}

#[test]
fn a_rolled_readout_shares_tones_only_with_its_branch_arm() {
    let (target, shared) = feedline_targets();
    let configuration = shared
        .control_configuration()
        .unwrap()
        .controllers()
        .next()
        .unwrap();
    let limits = ControllerLimits {
        shared_output_lines: Some(configuration),
        ..ControllerLimits::default()
    };
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };

    for share_arm in [false, true] {
        let placed = compile(
            &rolled_readouts(&target, share_arm, 1000).unwrap(),
            &options,
        )
        .unwrap()
        .lower(&[])
        .unwrap();
        let report = placed.check_limits(&limits).unwrap();
        assert!(report.unresolved.is_empty(), "{report:?}");
        assert!(!report.needs_summary);
        assert_eq!(report.violations.is_empty(), !share_arm, "{report:?}");
        assert_eq!(
            check(&placed, Some(&limits)).unwrap().violations,
            report.violations
        );

        let configured = shared.target().unwrap();
        let kernel = rolled_readouts(&configured, share_arm, 1000).unwrap();
        let placed = compile(&kernel, &options).and_then(|compiled| compiled.lower(&[]));
        if share_arm {
            assert_eq!(placed.unwrap_err().kind(), ErrorKind::ControllerLimit);
        } else {
            let placed = placed.unwrap();
            let detail = placed.detail().unwrap();
            let pulses: Vec<_> = detail
                .pulses
                .iter()
                .filter(|pulse| pulse.qudit == Some(0))
                .collect();
            assert_eq!(pulses.len(), 1000);
            let opposite = detail
                .pulses
                .iter()
                .find(|pulse| pulse.qudit == Some(2))
                .unwrap();
            let outer = opposite.conditions.first().unwrap();
            assert!(pulses.iter().all(|pulse| {
                pulse.conditions.first().is_some_and(|condition| {
                    condition.branch == outer.branch && condition.arm != outer.arm
                })
            }));
        }
    }
}

#[kernel]
fn a_new_branch_per_round() -> BuildResult<()> {
    let mut drive_output = drive_line(&qudit(0)?)?;
    let mut trigger = readout_line(&qudit(1)?)?;
    repeat(0..3, LoopMode::Recorded, {
        let outcome = readout(&mut trigger, square(100, 0.05)?)?;
        sync(&mut trigger, &mut drive_output)?;
        if outcome {
            drive(&mut drive_output, square(40, 0.1)?)?;
        } else {
            drive(&mut drive_output, square(40, 0.2)?)?;
        }
        sync(&mut trigger, &mut drive_output)?;
    })?;
    Ok(())
}

#[kernel]
fn branch_across_periods() -> BuildResult<()> {
    let mut feed = readout_line(&qudit(0)?)?;
    let mut other = readout_line(&qudit(2)?)?;
    let mut trigger = readout_line(&qudit(1)?)?;
    let outcome = readout(&mut trigger, square(100, 0.05)?)?;
    sync(&mut feed, &mut other)?;
    if outcome {
        repeat(0..1000, LoopMode::Recorded, {
            readout(&mut feed, square(100, 0.05)?)?;
            readout(&mut other, square(160, 0.05)?)?;
        })?;
    }
    Ok(())
}

#[test]
fn a_branch_across_different_periods_matches_python() {
    let (target, shared) = feedline_targets();
    let configuration = shared
        .control_configuration()
        .unwrap()
        .controllers()
        .next()
        .unwrap();
    let limits = ControllerLimits {
        shared_output_lines: Some(configuration),
        ..ControllerLimits::default()
    };
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };
    let program = compile(&branch_across_periods(&target).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let report = program.check_limits(&limits).unwrap();
    assert!(report.unresolved.is_empty(), "{report:?}");
    assert!(!report.needs_summary);
    assert_eq!(report.violations.len(), 1);
    let expected = "plays 2 tones at once from cycle 100 (the readouts of qudits 0, 2), and does so 1499 more times";
    assert!(report.violations[0].contains(expected), "{report:?}");
    let target = shared.target().unwrap();
    let error = compile(&branch_across_periods(&target).unwrap(), &options)
        .and_then(|compiled| compiled.lower(&[]))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert!(error.to_string().contains(expected), "{error}");
}

#[kernel]
fn drifting_readouts(trips: i64) -> BuildResult<()> {
    let mut feed = readout_line(&qudit(0)?)?;
    let mut other = readout_line(&qudit(2)?)?;
    repeat(0..trips, LoopMode::Recorded, {
        readout(&mut feed, square(100, 0.05)?)?;
        readout(&mut other, square(160, 0.05)?)?;
    })?;
    Ok(())
}

#[test]
fn a_large_mixed_period_feedline_matches_python_without_replay() {
    let (target, shared) = feedline_targets();
    let configuration = shared
        .control_configuration()
        .unwrap()
        .controllers()
        .next()
        .unwrap();
    let limits = ControllerLimits {
        shared_output_lines: Some(configuration),
        ..ControllerLimits::default()
    };
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };
    let trips = 2_700_000_000;
    let program = compile(&drifting_readouts(&target, trips).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let report = program.check_limits(&limits).unwrap();
    assert!(report.unresolved.is_empty(), "{report:?}");
    assert!(!report.needs_summary);
    assert_eq!(report.violations.len(), 1);
    let expected = "plays 2 tones at once from cycle 0 (the readouts of qudits 0, 2), and does so 4049999999 more times";
    assert!(report.violations[0].contains(expected), "{report:?}");
    let native_limit = program
        .check_limits(&ControllerLimits {
            max_events: Some(1),
            ..limits
        })
        .unwrap();
    assert!(native_limit.needs_summary, "{native_limit:?}");
    assert!(
        native_limit
            .violations
            .iter()
            .any(|row| row.contains(expected)),
        "{native_limit:?}"
    );
    let target = shared.target().unwrap();
    let error = compile(&drifting_readouts(&target, trips).unwrap(), &options)
        .and_then(|compiled| compiled.lower(&[]))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert!(error.to_string().contains(expected), "{error}");
}

#[kernel]
fn nested_readouts() -> BuildResult<()> {
    let mut feed = readout_line(&qudit(0)?)?;
    let mut other = readout_line(&qudit(2)?)?;
    repeat(0..200_000, LoopMode::Recorded, {
        repeat(0..71, LoopMode::Recorded, {
            sync(&mut feed, &mut other)?;
            readout(&mut feed, square(100, 0.05)?)?;
            readout(&mut other, square(100, 0.05)?)?;
        })?;
    })?;
    Ok(())
}

#[kernel]
fn nested_opposite_arms() -> BuildResult<()> {
    let mut feed = readout_line(&qudit(0)?)?;
    let mut other = readout_line(&qudit(2)?)?;
    let mut trigger = readout_line(&qudit(1)?)?;
    let outcome = readout(&mut trigger, square(100, 0.05)?)?;
    sync(&mut feed, &mut other)?;
    if outcome {
        readout(&mut other, square(40000, 0.05)?)?;
    } else {
        repeat(0..101, LoopMode::Recorded, {
            repeat(0..71, LoopMode::Recorded, {
                readout(&mut feed, square(100, 0.05)?)?;
            })?;
        })?;
    }
    Ok(())
}

#[test]
fn nested_feedline_replay_and_summary_match_python() {
    let (target, shared) = feedline_targets();
    let configuration = shared
        .control_configuration()
        .unwrap()
        .controllers()
        .next()
        .unwrap();
    let limits = ControllerLimits {
        shared_output_lines: Some(configuration),
        ..ControllerLimits::default()
    };
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };
    let program = compile(&nested_readouts(&target).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let report = program.check_limits(&limits).unwrap();
    assert!(report.unresolved.is_empty(), "{report:?}");
    assert!(!report.needs_summary);
    assert_eq!(report.violations.len(), 1);
    let expected = "plays 2 tones at once from cycle 0 (the readouts of qudits 0, 2), and does so 14199999 more times";
    assert!(report.violations[0].contains(expected), "{report:?}");
    let configured = shared.target().unwrap();
    let error = compile(&nested_readouts(&configured).unwrap(), &options)
        .and_then(|compiled| compiled.lower(&[]))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert!(error.to_string().contains(expected), "{error}");

    let opposite = compile(&nested_opposite_arms(&target).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let report = opposite.check_limits(&limits).unwrap();
    assert!(
        report.unresolved.is_empty() && report.violations.is_empty(),
        "{report:?}"
    );
    assert!(!report.needs_summary);
    compile(&nested_opposite_arms(&configured).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
}

#[kernel]
fn crowded_nested_readouts() -> BuildResult<()> {
    let mut feed = readout_line(&qudit(0)?)?;
    let mut other = readout_line(&qudit(2)?)?;
    readout(&mut other, square(40000, 0.05)?)?;
    repeat(0..101, LoopMode::Recorded, {
        repeat(0..71, LoopMode::Recorded, {
            readout(&mut feed, square(100, 0.05)?)?;
        })?;
    })?;
    Ok(())
}

#[kernel]
fn crowded_nested_branches() -> BuildResult<()> {
    let mut feed = readout_line(&qudit(0)?)?;
    let mut other = readout_line(&qudit(2)?)?;
    let mut trigger = readout_line(&qudit(1)?)?;
    let outcome = readout(&mut trigger, square(100, 0.05)?)?;
    readout(&mut other, square(40000, 0.05)?)?;
    repeat(0..101, LoopMode::Recorded, {
        repeat(0..71, LoopMode::Recorded, {
            if outcome {
                readout(&mut feed, square(100, 0.05)?)?;
            } else {
                readout(&mut feed, square(100, 0.08)?)?;
            }
        })?;
    })?;
    Ok(())
}

#[test]
fn crowded_nested_feedlines_match_python() {
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };
    for branched in [false, true] {
        let (target, shared) = feedline_targets_with_capacity(if branched { 2 } else { 1 });
        let configuration = shared
            .control_configuration()
            .unwrap()
            .controllers()
            .next()
            .unwrap();
        let limits = ControllerLimits {
            shared_output_lines: Some(configuration),
            ..ControllerLimits::default()
        };
        let build = if branched {
            crowded_nested_branches
        } else {
            crowded_nested_readouts
        };
        let placed = compile(&build(&target).unwrap(), &options)
            .unwrap()
            .lower(&[])
            .unwrap();
        let report = placed.check_limits(&limits).unwrap();
        assert!(report.unresolved.is_empty(), "{report:?}");
        assert!(!report.needs_summary);

        let configured = shared.target().unwrap();
        let checked = compile(&build(&configured).unwrap(), &options)
            .and_then(|compiled| compiled.lower(&[]));
        if branched {
            assert!(report.violations.is_empty(), "{report:?}");
            checked.unwrap();
        } else {
            let expected = "plays 2 tones at once from cycle 0 (the readouts of qudits 2, 0), and does so 399 more times";
            assert_eq!(report.violations.len(), 1);
            assert!(report.violations[0].contains(expected), "{report:?}");
            let error = checked.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ControllerLimit);
            assert!(error.to_string().contains(expected), "{error}");
        }
    }
}

#[kernel]
fn sliding_pair(next_tau: &ClassicalFunction, together: bool) -> BuildResult<()> {
    let mut first = drive_line(&qudit(0)?)?;
    let mut second = drive_line(&qudit(1)?)?;
    let mut request = submit_classical(next_tau, &[ClassicalArgument::Numbers(&[10.0.into()])])?;
    let answer = wait_classical(&mut request, None)?;
    let [ClassicalAnswer::Number(delay)] = answer.answers.as_slice() else {
        unreachable!("next_tau returns one number");
    };
    variable_wait(&mut first, delay.clone(), 16, Some(4000))?;
    if together {
        sync(&mut first, &mut second)?;
    }
    drive(&mut first, square(40, 0.1)?)?;
    if together {
        sync(&mut first, &mut second)?;
    } else {
        wait(&mut second, 600)?;
    }
    drive(&mut second, square(40, 0.1)?)?;
    Ok(())
}

#[test]
fn bounded_sliding_for_a_shared_drive_line_matches_python() {
    let mut data: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/sliding_order_system.json"
    ))
    .unwrap();
    data["control_system"]["max_concurrent_drives"] = Value::Null;
    let dedicated = QuantumSystem::from_dict(&data).unwrap().target().unwrap();
    data["control_system"]["controllers"][0]["drive_lines"] =
        json!([{"qudits": [0, 1], "max_concurrent_tones": 1}, 2]);
    let shared = QuantumSystem::from_dict(&data).unwrap();
    let target = shared.target().unwrap();
    let configuration = shared
        .control_configuration()
        .unwrap()
        .controllers()
        .next()
        .unwrap();
    let limits = ControllerLimits {
        shared_output_lines: Some(configuration),
        ..ControllerLimits::default()
    };
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };
    let mut next_tau = ClassicalFunction::new("next_tau", 50.0);
    next_tau.args = vec![ClassicalType::F64];
    next_tau.results = vec![ClassicalType::F64];
    next_tau.nominal_ns = 0.0;

    let scheduled = compile(
        &sliding_pair(&dedicated, &next_tau, false).unwrap(),
        &options,
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let report = scheduled.check_limits(&limits).unwrap();
    assert!(
        report.unresolved.is_empty() && !report.needs_summary,
        "{report:?}"
    );
    let expected = concat!(
        "the drive line of qudits 0..1 (controllers[0].drive_lines[0]) can play 2 tones at once from cycle 600: ",
        "what follows the wait on d0 that ends at cycle 117 (up to 3984 cycles later) starts later in a run than it is placed, ",
        "each wait's length counted as independent of the others'; it plays at most 1 (max_concurrent_tones): ",
        "sync the lines after the wait, so that they wait together, give the wait bounds that keep them apart, ",
        "or raise its max_concurrent_tones",
    );
    assert_eq!(report.violations, [expected]);
    let refused = compile(&sliding_pair(&target, &next_tau, false).unwrap(), &options)
        .and_then(|compiled| compiled.lower(&[]))
        .unwrap_err();
    assert_eq!(refused.kind(), ErrorKind::ControllerLimit);
    assert!(refused.to_string().contains(expected), "{refused}");

    let scheduled = compile(&sliding_pair(&target, &next_tau, true).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let report = scheduled.check_limits(&limits).unwrap();
    assert!(
        report.violations.is_empty() && report.unresolved.is_empty(),
        "{report:?}"
    );
}

#[kernel]
fn many_rolled_waits(next_tau: &ClassicalFunction) -> BuildResult<()> {
    let mut first = readout_line(&qudit(0)?)?;
    let mut other = readout_line(&qudit(1)?)?;
    repeat(0..3_000_000, LoopMode::Recorded, {
        readout(&mut first, square(200, 0.05)?)?;
        let mut request =
            submit_classical(next_tau, &[ClassicalArgument::Numbers(&[10.0.into()])])?;
        let answer = wait_classical(&mut request, None)?;
        let [ClassicalAnswer::Number(delay)] = answer.answers.as_slice() else {
            unreachable!("next_tau returns one number");
        };
        variable_wait(&mut first, delay.clone(), 16, Some(4000))?;
    })?;
    wait(&mut other, 9000)?;
    readout(&mut other, square(200, 0.05)?)?;
    Ok(())
}

#[test]
fn three_million_shared_readout_waits_match_python_without_replay() {
    let mut data: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/sliding_order_system.json"
    ))
    .unwrap();
    data["control_system"]["max_concurrent_drives"] = Value::Null;
    data["control_system"]["controllers"][0]["readout_lines"] = json!([0, 1]);
    let dedicated = QuantumSystem::from_dict(&data).unwrap().target().unwrap();
    data["control_system"]["controllers"][0]["readout_lines"] =
        json!([{"qudits": [0, 1], "max_concurrent_tones": 1}]);
    let shared = QuantumSystem::from_dict(&data).unwrap();
    let configuration = shared
        .control_configuration()
        .unwrap()
        .controllers()
        .next()
        .unwrap();
    let limits = ControllerLimits {
        shared_output_lines: Some(configuration),
        ..ControllerLimits::default()
    };
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };
    let mut next_tau = ClassicalFunction::new("next_tau", 50.0);
    next_tau.args = vec![ClassicalType::F64];
    next_tau.results = vec![ClassicalType::F64];
    next_tau.nominal_ns = 0.0;
    let scheduled = compile(&many_rolled_waits(&dedicated, &next_tau).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let report = scheduled.check_limits(&limits).unwrap();
    assert_eq!(report.violations.len(), 1, "{report:?}");
    assert!(
        report.unresolved.is_empty() && !report.needs_summary,
        "{report:?}"
    );
    let violation = &report.violations[0];
    assert!(
        violation.contains("can play 2 tones at once from cycle 9000"),
        "{violation}"
    );
    assert!(violation.contains("2999996 more such waits"), "{violation}");

    let target = shared.target().unwrap();
    let error = compile(&many_rolled_waits(&target, &next_tau).unwrap(), &options)
        .and_then(|compiled| compiled.lower(&[]))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert!(error.to_string().contains(violation), "{error}");
}

#[kernel]
fn many_rolled_drive_waits(next_tau: &ClassicalFunction) -> BuildResult<()> {
    let mut first = drive_line(&qudit(0)?)?;
    let mut other = drive_line(&qudit(1)?)?;
    repeat(0..3_000_000, LoopMode::Recorded, {
        drive(&mut first, square(40, 0.1)?)?;
        let mut request =
            submit_classical(next_tau, &[ClassicalArgument::Numbers(&[10.0.into()])])?;
        let answer = wait_classical(&mut request, None)?;
        let [ClassicalAnswer::Number(delay)] = answer.answers.as_slice() else {
            unreachable!("next_tau returns one number");
        };
        variable_wait(&mut first, delay.clone(), 16, Some(4000))?;
    })?;
    wait(&mut other, 9000)?;
    drive(&mut other, square(40, 0.1)?)?;
    Ok(())
}

#[test]
fn three_million_waits_check_global_drive_and_readout_limits_without_replay() {
    let mut data: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/sliding_order_system.json"
    ))
    .unwrap();
    data["control_system"]["max_concurrent_drives"] = Value::Null;
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };
    let mut next_tau = ClassicalFunction::new("next_tau", 50.0);
    next_tau.args = vec![ClassicalType::F64];
    next_tau.results = vec![ClassicalType::F64];
    next_tau.nominal_ns = 0.0;

    for delayed in [false, true] {
        let controller = &mut data["control_system"]["controllers"][0];
        let drive_delay = if delayed { 7.0 } else { 0.0 };
        let readout_delay = if delayed { 3.0 } else { 0.0 };
        controller["drive_lines"] = json!([0, {"qudit": 1, "delay_ns": drive_delay}, 2]);
        controller["readout_lines"] = json!([0, {"qudit": 1, "delay_ns": readout_delay}]);
        for (readout, label, field) in [
            (false, "drives", "max_concurrent_drives"),
            (true, "readouts", "max_concurrent_readouts"),
        ] {
            let mut lower = |limit| {
                data["control_system"][field] = json!(limit);
                let target = QuantumSystem::from_dict(&data).unwrap().target().unwrap();
                let kernel = if readout {
                    many_rolled_waits(&target, &next_tau)
                } else {
                    many_rolled_drive_waits(&target, &next_tau)
                }
                .unwrap();
                compile(&kernel, &options).and_then(|compiled| compiled.lower(&[]))
            };
            let refused = lower(1).unwrap_err();
            assert_eq!(refused.kind(), ErrorKind::ControllerLimit, "{refused}");
            let diagnostic = refused.to_string();
            // Python counts the undelayed placement even when the controller
            // moves the second drive to cycle 9014 or readout to cycle 9006.
            assert!(
                diagnostic.contains(&format!("2 {label} can play at once from cycle 9000")),
                "delayed={delayed}: {diagnostic}"
            );
            assert!(
                diagnostic.contains("2999996 more such waits"),
                "{diagnostic}"
            );
            assert!(
                diagnostic.contains(&format!("at most 1 ({field})")),
                "{diagnostic}"
            );
            assert!(
                check(&lower(2).unwrap(), None)
                    .unwrap()
                    .violations
                    .is_empty()
            );
            data["control_system"][field] = Value::Null;
        }
    }
}

#[test]
fn the_full_walk_gives_each_iteration_its_own_branch_identity() {
    let target = cudaq_pulse::Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };
    let scheduled = compile(&a_new_branch_per_round(&target).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let detail = scheduled.detail().unwrap();
    let mut identities = BTreeSet::new();
    for round in 0..3 {
        let arms: Vec<_> = detail
            .pulses
            .iter()
            .filter(|pulse| pulse.qudit == Some(0) && pulse.iteration == [round])
            .map(|pulse| pulse.conditions.first().unwrap())
            .collect();
        assert_eq!(arms.len(), 2);
        assert_eq!(arms[0].branch, arms[1].branch);
        assert_ne!(arms[0].arm, arms[1].arm);
        assert!(identities.insert(arms[0].branch));
    }
}
