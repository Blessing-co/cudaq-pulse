// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, ClassicalAnswer, ClassicalFunction, ClassicalType, CompileOptions,
    ControllerLimits, ErrorKind, Gate, LineRole, LoopMode, Param, Schedule, Target, compile,
    compiler::{FlatScheduleUsage, LineUsage, ScheduleSummary, compile_summary},
    controller::check,
    kernel,
};
use serde_json::{Value, json};

const UNLIMITED: &[u8] = include_bytes!("../../../docs/rust/targets/transmon_surface17.json");
const TWO_LANES: &[u8] =
    include_bytes!("../../../docs/rust/targets/scheduling_transmons_two_lanes.json");
const CONTROLLER: &[u8] =
    include_bytes!("../../../docs/rust/targets/scheduling_transmons_feedback.json");

#[kernel]
fn three() -> BuildResult<()> {
    let mut a = drive_line(&qudit(0)?)?;
    let mut b = drive_line(&qudit(1)?)?;
    let mut c = drive_line(&qudit(2)?)?;
    let x = drive_calibration(&a, Gate::X, [0, 1])?;
    drive_calibrated(&mut a, x)?;
    let x = drive_calibration(&b, Gate::X, [0, 1])?;
    drive_calibrated(&mut b, x)?;
    let x = drive_calibration(&c, Gate::X, [0, 1])?;
    drive_calibrated(&mut c, x)?;
    drive_calibrated(&mut c, x)?;
    sync(&mut a, &mut b, &mut c)
}

#[kernel]
fn nested() -> BuildResult<()> {
    let mut a = drive_line(&qudit(0)?)?;
    let mut b = drive_line(&qudit(1)?)?;
    repeat(0..100, LoopMode::Recorded, {
        drive(&mut a, square(16, 0.1)?)?;
        repeat(0..10, LoopMode::Recorded, {
            drive(&mut b, square(8, 0.1)?)?;
        })?;
        sync(&mut a, &mut b)?;
    })
}

#[kernel]
fn feedback_rounds() -> BuildResult<()> {
    let mut r = readout_line(&qudit(0)?)?;
    let mut a = drive_line(&qudit(0)?)?;
    let mut b = drive_line(&qudit(1)?)?;
    repeat(0..5, LoopMode::Recorded, {
        let measured = readout(&mut r, square(40, 0.05)?)?;
        sync(&mut r, &mut a, &mut b)?;
        if measured {
            drive(&mut a, square(24, 0.1)?)?;
        } else {
            drive(&mut b, square(24, 0.1)?)?;
        }
        sync(&mut r, &mut a, &mut b)?;
    })
}

#[kernel]
fn long_rounds() -> BuildResult<()> {
    let mut a = drive_line(&qudit(0)?)?;
    let mut b = drive_line(&qudit(1)?)?;
    repeat(0..1_000_000_000_000_i64, LoopMode::Recorded, {
        drive(&mut a, square(4, 0.1)?)?;
        drive(&mut b, square(8, 0.1)?)?;
        sync(&mut a, &mut b)?;
    })
}

#[kernel]
fn long_rounds_with_waits() -> BuildResult<()> {
    let mut a = drive_line(&qudit(0)?)?;
    let mut b = drive_line(&qudit(1)?)?;
    wait(&mut a, 6)?;
    sync(&mut a, &mut b)?;
    repeat(0..1_000_000_000_000_i64, LoopMode::Recorded, {
        drive(&mut a, square(4, 0.1)?)?;
        drive(&mut b, square(8, 0.1)?)?;
        sync(&mut a, &mut b)?;
    })?;
    wait(&mut b, 4)
}

fn compare(report: &FlatScheduleUsage, expected: &Value) {
    assert_eq!(json!(report.duration_cycles), expected["duration_cycles"]);
    assert_eq!(json!(report.clock_ghz), expected["clock_ghz"]);
    assert_eq!(json!(report.pulses), expected["pulses"]);
    assert_eq!(json!(report.violation_count()), expected["violation_count"]);
    let lanes = json!({
        "drive": {"peak": report.drive.peak, "most": report.drive.most},
        "readout": {"peak": report.readout.peak, "most": report.readout.most},
    });
    assert_eq!(lanes, expected["lanes"]);
    assert_eq!(line_rows(&report.lines), expected["lines"]);
}

fn line_rows(lines: &[LineUsage]) -> Value {
    let lines = lines.iter().map(|line| {
        let role = match line.role {
            LineRole::Drive => "drive",
            LineRole::Readout => "readout",
        };
        json!({
            "line": line.line, "role": role, "qudit": line.qudit, "controller": line.controller,
            "pulses": line.pulses, "busy_cycles": line.busy_cycles, "idle_cycles": line.idle_cycles,
            "tones": line.tones, "waveform_samples": line.waveform_samples,
        })
    }).collect::<Vec<_>>();
    json!(lines)
}

fn compare_summary(report: &ScheduleSummary, expected: &Value) {
    let loops = report.loops.iter().map(|row| json!({
        "trips": row.trips, "parent": row.parent,
        "start_cycles": row.start_cycles, "period_cycles": row.period_cycles,
        "line_period_cycles": row.line_period_cycles, "line_busy_cycles": row.line_busy_cycles,
        "line_ends_round": row.line_ends_round,
    })).collect::<Vec<_>>();
    let detectors = report
        .detectors
        .iter()
        .map(|row| {
            json!({
                "detector": row.detector, "controller": row.controller, "readouts": row.readouts,
                "busy_cycles": row.busy_cycles, "held_cycles": row.held_cycles,
            })
        })
        .collect::<Vec<_>>();
    let links = report.links.iter().map(|row| json!({
        "link": row.name.as_ref().map_or_else(|| json!(row.link), |name| json!(name)),
        "controller": row.controller, "calls": row.calls_per_shot, "busy_cycles": row.busy_cycles,
        "peak_slots": row.peak_slots_used, "slots": row.slots,
        "min_slack_cycles": row.min_slack_cycles,
    })).collect::<Vec<_>>();
    assert_eq!(
        json!({
            "duration_cycles": report.duration_cycles, "clock_ghz": report.clock_ghz,
            "exact": report.exact, "pulses": report.pulses,
            "min_feedback_cycles": report.min_feedback_cycles,
            "lanes": {
                "drive": {"peak": report.drive.peak, "most": report.drive.most},
                "readout": {"peak": report.readout.peak, "most": report.readout.most},
            },
            "lines": line_rows(&report.lines), "loops": loops, "detectors": detectors,
            "links": links, "exceeded": report.exceeded, "violation_count": report.violation_count(),
        }),
        *expected
    );
    assert!(report.programs.is_empty());
}

#[test]
fn flat_schedule_uses_python_resource_counts_and_limit_values() {
    let expected: Value =
        serde_json::from_str(include_str!("../../../tests/parity/schedule_usage.json")).unwrap();
    let unlimited = Target::from_json(UNLIMITED).unwrap();
    let two_lanes = Target::from_json(TWO_LANES).unwrap();
    for (schedule, target) in [
        (Schedule::Asap, &unlimited),
        (Schedule::Alap, &unlimited),
        (Schedule::Rcp, &two_lanes),
        (Schedule::AlapRcp, &two_lanes),
    ] {
        let kernel = three(target).unwrap();
        let options = CompileOptions {
            schedule,
            ..Default::default()
        };
        let program = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
        compare(&program.flat_usage().unwrap(), &expected[schedule.as_str()]);
        compare_summary(&program.summary().unwrap(), &expected[schedule.as_str()]);
    }

    let mut small: Value = serde_json::from_slice(CONTROLLER).unwrap();
    small["control_system"]["controllers"][0]["limits"]["max_pulses"] = 3.into();
    let small = Target::from_json(small.to_string()).unwrap();
    let kernel = three(&small).unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let error = compile(&kernel, &options)
        .and_then(|kernel| kernel.lower(&[]))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    let summary = compile_summary(&kernel, &options, &[], &[]).unwrap();
    compare_summary(&summary, &expected["refused"]);

    let options = CompileOptions {
        check_program_limits: false,
        ..options
    };
    let program = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
    let report = program.flat_usage().unwrap();
    let expected = &expected["refused"];
    compare(&report, expected);
    let [memory, lanes] = expected["exceeded"].as_array().unwrap().as_slice() else {
        panic!("expected pulse memory and lane violations");
    };
    assert_eq!(memory["limit"], "max_pulses");
    assert_eq!(
        report.controller_violations,
        [format!(
            "{}: {} drives and readouts, a rolled loop's body counted once; the controller holds at most {}",
            memory["where"].as_str().unwrap(),
            memory["value"],
            memory["bound"],
        )]
    );
    assert_eq!(lanes["limit"], "max_concurrent_drives");
    assert_eq!(json!(report.drive.first_violation_cycle), lanes["cycle"]);
    assert_eq!(json!(report.drive.peak), lanes["value"]);
    assert_eq!(json!(report.drive.most), lanes["bound"]);
}

#[test]
fn refused_bound_call_summary_cannot_enter_the_lowering_cache() {
    #[kernel]
    fn bound_drive() -> BuildResult<()> {
        let mut line = drive_line(&qudit(0)?)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        drive(&mut line, square(16, amplitude.expr())?)
    }

    let mut document: Value = serde_json::from_slice(CONTROLLER).unwrap();
    document["control_system"]["controllers"][0]["limits"]["max_amplitude"] = json!(0.2);
    let target = Target::from_json(document.to_string()).unwrap();
    let compiled = compile(&bound_drive(&target).unwrap(), &CompileOptions::default()).unwrap();
    let refused = [Argument::Float(0.4)];
    let allowed = [Argument::Float(0.1)];
    compiled.lower(&allowed).unwrap();
    assert_eq!(
        compiled.lower(&refused).unwrap_err().kind(),
        ErrorKind::ControllerLimit
    );
    let report = compiled.summary(&refused).unwrap();
    assert_eq!(report.pulses, 1);
    assert_eq!(report.violation_count(), 1);
    assert_eq!(
        json!(report.exceeded),
        json!([{
            "where": "controllers[0]", "limit": "max_amplitude", "line": 0,
            "value": 0.4, "bound": 0.2, "unit": "amplitude", "cycle": 0, "count": 1,
        }])
    );
    assert_eq!(
        compiled.lower(&refused).unwrap_err().kind(),
        ErrorKind::ControllerLimit
    );
    assert_eq!(compiled.summary(&allowed).unwrap().violation_count(), 0);
}

#[test]
fn summary_keeps_the_full_counts_of_sampled_minimum_pulse_violations() {
    #[kernel]
    fn short_rounds(trips: i64) -> BuildResult<()> {
        let mut line = drive_line(&qudit(0)?)?;
        repeat(0..trips, LoopMode::Recorded, {
            drive(&mut line, square(4, 0.1)?)?;
            wait(&mut line, 4)?;
        })
    }

    let expected: Value =
        serde_json::from_str(include_str!("../../../tests/parity/schedule_usage.json")).unwrap();
    let mut document: Value = serde_json::from_slice(CONTROLLER).unwrap();
    document["control_system"]["max_concurrent_drives"] = Value::Null;
    document["control_system"]["controllers"][0]["limits"]["min_pulse_cycles"] = json!(8);
    let target = Target::from_json(document.to_string()).unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let report = compile_summary(&short_rounds(&target, 100).unwrap(), &options, &[], &[]).unwrap();
    compare_summary(&report, &expected["short_rounds"]);
    assert_eq!(report.controller_limits.violations.len(), 64);

    let options = CompileOptions {
        check_program_limits: false,
        ..options
    };
    let limits = ControllerLimits {
        min_pulse_cycles: 8,
        ..ControllerLimits::default()
    };
    let placed = compile(&short_rounds(&target, 100).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let expected_checks = &expected["pulse_length_check"];
    for limit in [None, Some(&limits)] {
        let report = check(&placed, limit).unwrap();
        assert_eq!(report.violation_count, 100);
        assert_eq!(
            json!(report.violations),
            expected_checks["eager_violations"]
        );
    }

    for trips in [10_000, 10_001] {
        let placed = compile(&short_rounds(&target, trips).unwrap(), &options)
            .unwrap()
            .lower(&[])
            .unwrap();
        let boundary = &expected_checks["boundary"][trips.to_string()];
        for limit in [None, Some(&limits)] {
            let report = check(&placed, limit).unwrap();
            assert_eq!(json!(report.violation_count), boundary["count"]);
            assert_eq!(json!(report.violations[0]), boundary["first"]);
            assert_indexed_pulse_lengths(&report, boundary);
            if boundary["eager"].as_bool().unwrap() {
                assert_eq!(report.violations.len() as u64, report.violation_count);
                assert_eq!(json!(report.violations.last()), boundary["last"]);
            } else {
                assert_eq!(report.violations.len(), 64);
            }
        }
    }
}

fn assert_indexed_pulse_lengths(
    report: &cudaq_pulse::compiler::ConfiguredControllerLimitReport,
    expected: &Value,
) {
    let count = expected["count"].as_u64().unwrap();
    assert_eq!(report.violation_count, count);
    for (index, field) in [(0, "first"), (count / 2, "middle"), (count - 1, "last")] {
        let message = report.violation(index).unwrap().unwrap();
        assert_eq!(message.as_ref(), expected[field].as_str().unwrap());
    }
    assert_eq!(report.violation(count).unwrap(), None);
}

#[test]
fn controller_pulse_length_violations_index_nested_rounds() {
    #[kernel]
    fn nested_pulse_lengths() -> BuildResult<()> {
        let mut line = drive_line(&qudit(0)?)?;
        repeat(0..1_000_000_000_000_i64, LoopMode::Recorded, {
            drive(&mut line, square(4, 0.1)?)?;
            repeat(0..3, LoopMode::Recorded, {
                wait(&mut line, 4)?;
                drive(&mut line, square(16, 0.1)?)?;
            })?;
            wait(&mut line, 4)?;
        })
    }

    let mut document: Value = serde_json::from_slice(CONTROLLER).unwrap();
    document["control_system"]["max_concurrent_drives"] = Value::Null;
    let controller = &mut document["control_system"]["controllers"][0]["limits"];
    controller["min_pulse_cycles"] = json!(8);
    controller["max_pulse_cycles"] = json!(12);
    let target = Target::from_json(document.to_string()).unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        check_program_limits: false,
        ..Default::default()
    };
    let placed = compile(&nested_pulse_lengths(&target).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let limits = ControllerLimits {
        min_pulse_cycles: 8,
        max_pulse_cycles: Some(12),
        ..ControllerLimits::default()
    };
    let expected: Value =
        serde_json::from_str(include_str!("../../../tests/parity/schedule_usage.json")).unwrap();
    let expected = &expected["pulse_length_check"]["nested"];
    for limit in [None, Some(&limits)] {
        let report = check(&placed, limit).unwrap();
        assert_eq!(report.violations.len(), 64);
        assert_indexed_pulse_lengths(&report, expected);
    }
}

#[test]
fn summary_matches_python_for_nested_rounds_and_feedback() {
    let expected: Value =
        serde_json::from_str(include_str!("../../../tests/parity/schedule_usage.json")).unwrap();
    let target = Target::from_json(UNLIMITED).unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let program = compile(&nested(&target).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    compare_summary(&program.summary().unwrap(), &expected["nested"]);

    let mut feedback: Value = serde_json::from_slice(CONTROLLER).unwrap();
    let control = &mut feedback["control_system"];
    control["max_concurrent_drives"] = Value::Null;
    control["readout_latency_cycles"] = 0.into();
    let limits = &mut control["controllers"][0]["limits"];
    limits["feedback_latency_cycles"] = 0.into();
    limits["detectors"] = json!({"0": 4});
    limits["detector_recovery_cycles"] = 7.into();
    let feedback = Target::from_json(feedback.to_string()).unwrap();
    let program = compile(&feedback_rounds(&feedback).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    compare_summary(&program.summary().unwrap(), &expected["feedback_rounds"]);
}

#[test]
fn a_long_repeated_round_reports_exact_lane_peaks() {
    let expected: Value =
        serde_json::from_str(include_str!("../../../tests/parity/schedule_usage.json")).unwrap();
    let target = Target::from_json(UNLIMITED).unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let report = compile_summary(&long_rounds(&target).unwrap(), &options, &[], &[]).unwrap();
    compare_summary(&report, &expected["long_rounds"]);
    let kernel = long_rounds_with_waits(&target).unwrap();
    let report = compile_summary(&kernel, &options, &[], &[]).unwrap();
    compare_summary(&report, &expected["long_rounds_with_waits"]);
}

fn probe_summary_target() -> Target {
    let mut source: Value = serde_json::from_slice(CONTROLLER).unwrap();
    let control = &mut source["control_system"];
    control["max_concurrent_drives"] = Value::Null;
    control["readout_latency_cycles"] = json!(0);
    control["controllers"][0]["limits"]["feedback_latency_cycles"] = json!(0);
    control["controllers"][0]["limits"]["detectors"] = json!({"0": 4});
    control["controllers"][0]["limits"]["detector_recovery_cycles"] = json!(7);
    Target::from_json(source.to_string()).unwrap()
}

#[test]
fn probe_waveforms_preserve_python_schedule_resource_counts() {
    #[kernel]
    fn probe_with_readout() -> BuildResult<()> {
        let mut line = readout_line(&qudit(0)?)?;
        let signal = probe(&mut line, square(48, 0.05)?)?;
        acquire(
            signal,
            square_complex(16, 1.0, 0.0)?,
            8,
            &[[0.0, 0.0, 0.002], [1.0, 0.0, 0.0]],
        )?;
        readout(&mut line, square(32, 0.07)?)?;
        Ok(())
    }

    let expected: Value =
        serde_json::from_str(include_str!("../../../tests/parity/schedule_usage.json")).unwrap();
    let target = probe_summary_target();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let report =
        compile_summary(&probe_with_readout(&target).unwrap(), &options, &[], &[]).unwrap();
    compare_summary(&report, &expected["probe_with_readout"]);
}

#[test]
fn probes_contribute_pulses_and_line_timing_in_recorded_rounds() {
    #[kernel]
    fn probed_rounds() -> BuildResult<()> {
        let mut drive_channel = drive_line(&qudit(0)?)?;
        let mut readout_channel = readout_line(&qudit(0)?)?;
        repeat(0..3, LoopMode::Recorded, {
            drive(&mut drive_channel, square(20, 0.1)?)?;
            sync(&mut drive_channel, &mut readout_channel)?;
            let signal = probe(&mut readout_channel, square(100, 0.05)?)?;
            acquire(
                signal,
                square_complex(60, 1.0, 0.0)?,
                10,
                &[[0.0, 0.0, 0.002], [1.0, 0.0, 0.0]],
            )?;
            sync(&mut drive_channel, &mut readout_channel)?;
        })?;
        readout(&mut readout_channel, square(40, 0.05)?)?;
        Ok(())
    }

    let target = probe_summary_target();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let kernel = probed_rounds(&target).unwrap();
    let report = compile_summary(&kernel, &options, &[], &[]).unwrap();
    assert_eq!(report.duration_cycles, 400);
    assert_eq!(report.pulses, 7);
    let [drive, readout] = report.lines.as_slice() else {
        panic!("expected one drive line and one readout line");
    };
    assert_eq!(drive.role, LineRole::Drive);
    assert_eq!(readout.role, LineRole::Readout);
    assert_eq!(readout.pulses, 4);
    assert_eq!(readout.busy_cycles, 340);
    assert_eq!(readout.idle_cycles, 60);
    let [round] = report.loops.as_slice() else {
        panic!("expected one recorded loop");
    };
    assert_eq!(round.trips, 3);
    assert_eq!(round.start_cycles, Some(0));
    assert_eq!(round.period_cycles, Some(120));
    assert_eq!(round.line_period_cycles, [Some(120), Some(120)]);
    assert_eq!(round.line_busy_cycles, [20, 100]);
    assert_eq!(round.line_ends_round, [false, true]);
    let [detector] = report.detectors.as_slice() else {
        panic!("expected one detector");
    };
    assert_eq!(detector.readouts, 1);
    assert_eq!(detector.busy_cycles, 40);
    assert_eq!(detector.held_cycles, 47);
}

#[test]
fn probe_line_usage_and_detector_usage_can_select_different_branch_arms() {
    #[kernel]
    fn conditional_probe() -> BuildResult<()> {
        let mut line = readout_line(&qudit(0)?)?;
        let measured = readout(&mut line, square(32, 0.05)?)?;
        if measured {
            let signal = probe(&mut line, square(96, 0.05)?)?;
            acquire(
                signal,
                square_complex(32, 1.0, 0.0)?,
                8,
                &[[0.0, 0.0, 0.002], [1.0, 0.0, 0.0]],
            )?;
        } else {
            readout(&mut line, square(20, 0.05)?)?;
            readout(&mut line, square(20, 0.05)?)?;
        }
        Ok(())
    }

    let target = probe_summary_target();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let kernel = conditional_probe(&target).unwrap();
    let report = compile_summary(&kernel, &options, &[], &[]).unwrap();
    let [line] = report.lines.as_slice() else {
        panic!("expected one readout line");
    };
    assert_eq!(report.pulses, 2);
    assert_eq!(line.pulses, 2);
    assert_eq!(line.busy_cycles, 128);
    let [detector] = report.detectors.as_slice() else {
        panic!("expected one detector");
    };
    assert_eq!(detector.readouts, 3);
    assert_eq!(detector.busy_cycles, 72);
    assert_eq!(detector.held_cycles, 93);
}

#[test]
fn variable_waits_match_the_python_minimum_schedule_and_lane_certainty() {
    #[kernel]
    fn variable_round(delay: &ClassicalFunction, tied: bool) -> BuildResult<()> {
        let mut a = drive_line(&qudit(0)?)?;
        let mut b = drive_line(&qudit(1)?)?;
        drive(&mut b, square(400, 0.01)?)?;
        if tied {
            sync(&mut a, &mut b)?;
        }
        let mut pending = submit_classical(delay, &[])?;
        let reply = wait_classical(&mut pending, None)?;
        let [ClassicalAnswer::Number(cycles)] = reply.answers.as_slice() else {
            unreachable!("schedule_delay returns one scalar");
        };
        variable_wait(&mut a, cycles.clone(), 8, Some(100))?;
        drive(&mut a, square(40, 0.1)?)?;
        drive(&mut b, square(16, 0.1)?)
    }

    let expected: Value =
        serde_json::from_str(include_str!("../../../tests/parity/schedule_usage.json")).unwrap();
    let target = Target::from_json(UNLIMITED).unwrap();
    let mut delay = ClassicalFunction::new("schedule_delay", 50.0);
    delay.results = vec![ClassicalType::F64];
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    for (tied, label) in [(false, "variable_sliding"), (true, "variable_tied")] {
        let kernel = variable_round(&target, &delay, tied).unwrap();
        let report = compile_summary(&kernel, &options, &[], &[]).unwrap();
        compare_summary(&report, &expected[label]);
    }
}
