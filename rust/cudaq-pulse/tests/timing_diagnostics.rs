// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::error::Error as _;

use cudaq_pulse::{
    Error, ErrorCode, ErrorKind, Module, NativeError, ReadOptions, ScheduleOptions, TimingProblem,
};

const ORACLE: &str = include_str!("../../../tests/parity/fixtures/frontend_diagnostics.json");

fn assert_timing_problems<'a>(
    problems: impl Iterator<Item = TimingProblem<'a>>,
    expected: &serde_json::Value,
) {
    let expected = expected["problems"].as_array().unwrap();
    let actual = problems.collect::<Vec<_>>();
    assert_eq!(actual.len(), expected.len());
    for (problem, oracle) in actual.into_iter().zip(expected) {
        assert_eq!(Some(problem.message), oracle["message"].as_str());
        assert_eq!(Some(problem.fix), oracle["fix"].as_str());
    }
}

#[cfg(feature = "macros")]
#[test]
fn cross_controller_outcome_diagnostic_matches_python() {
    use cudaq_pulse::{BuildResult, CompileOptions, Target, compile, kernel};

    #[kernel]
    fn flip_other() -> BuildResult<()> {
        let mut source = readout_line(&runtime_qudit(0)?)?;
        let mut destination = drive_line(&runtime_qudit(1)?)?;
        let outcome = readout(&mut source, square(200, 0.05)?)?;
        sync(&mut source, &mut destination)?;
        if outcome {
            drive(&mut destination, gaussian(40, 0.5, 10)?)?;
        }
        Ok(())
    }

    let targets: serde_json::Value =
        serde_json::from_str(include_str!("../../../docs/rust/targets/isa_limits.json")).unwrap();
    let target = Target::from_json(targets["local_only"].to_string()).unwrap();
    let kernel = flip_other(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    compiled.lower_placed(&[], &[0, 1]).unwrap();
    let error = compiled.lower_placed(&[], &[0, 2]).unwrap_err();
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["compile_cross_controller_outcome"];
    assert_eq!(expected["kind"], "ControllerLimitError");
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert_eq!(
        error.error_code().map(ErrorCode::as_str),
        expected["code"].as_str()
    );
    assert_eq!(error.location().is_none(), expected["location"].is_null());
    assert_eq!(
        error.problems().count(),
        expected["problems"].as_array().unwrap().len()
    );
    let message = expected["exact_message"].as_str().unwrap();
    assert_eq!(error.to_string(), message);

    let raw = error.source().unwrap().source().unwrap();
    let raw = raw.downcast_ref::<NativeError>().unwrap();
    let violation = message
        .strip_prefix("the program does not fit the control system:\n  ")
        .unwrap();
    assert_eq!(raw.error_code(), Some(ErrorCode::ControllerLimit));
    assert_eq!(raw.message.as_deref(), Some(violation));

    let unchecked = compile(
        &kernel,
        &CompileOptions {
            check_program_limits: false,
            ..CompileOptions::default()
        },
    )
    .unwrap()
    .lower_placed(&[], &[0, 2])
    .unwrap();
    let report = unchecked.check_configured_limits().unwrap();
    assert_eq!(report.violations, [violation]);
    assert_eq!(report.violation_count, 1);
}

#[cfg(feature = "macros")]
#[test]
fn unclocked_alignment_reports_each_controller_like_python() {
    use cudaq_pulse::{BuildResult, CompileError, CompileOptions, Target, compile, kernel};

    #[kernel]
    fn joint() -> BuildResult<()> {
        let mut first = drive_line(&qudit(0)?)?;
        let mut second = drive_line(&qudit(2)?)?;
        drive(&mut first, gaussian(40, 0.25, 10)?)?;
        sync(&mut first, &mut second)?;
        let flat = square(40, 0.1)?;
        drive(&mut first, flat)?;
        drive(&mut second, flat)
    }

    let targets: serde_json::Value =
        serde_json::from_str(include_str!("../../../docs/rust/targets/isa_limits.json")).unwrap();
    let mut system = targets["unclocked"].clone();
    let target = Target::from_json(system.to_string()).unwrap();
    let lower = |target| {
        let kernel = joint(target).unwrap();
        compile(&kernel, &CompileOptions::default())?.lower(&[])
    };
    let error = lower(&target).unwrap_err();
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["compile_unclocked_alignment"];
    assert_eq!(expected["kind"], "ControllerLimitError");
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert_eq!(
        error.error_code().map(ErrorCode::as_str),
        expected["code"].as_str()
    );
    assert_eq!(error.location().is_none(), expected["location"].is_null());
    assert_eq!(
        error.problems().count(),
        expected["problems"].as_array().unwrap().len()
    );
    assert_eq!(error.to_string(), expected["exact_message"]);

    let CompileError::Native {
        error: Error::UnclockedAlignment { violations, .. },
        ..
    } = &error
    else {
        panic!("expected structured alignment violations");
    };
    assert_eq!(violations.len(), 2);
    let raw = error.source().unwrap().source().unwrap();
    let raw = raw.downcast_ref::<NativeError>().unwrap();
    assert_eq!(raw.error_code(), Some(ErrorCode::ControlSystem));
    let raw: Vec<_> = raw.message.as_deref().unwrap().lines().collect();
    assert_eq!(raw.len(), 2);
    for (diagnostic, violation) in raw.into_iter().zip(violations) {
        assert_eq!(diagnostic, violation.replace(" (toy.sequencer)", ""));
    }

    let placed = compile(
        &joint(&target).unwrap(),
        &CompileOptions {
            check_program_limits: false,
            ..CompileOptions::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let report = placed.check_configured_limits().unwrap();
    assert_eq!(&report.violations, violations);
    assert_eq!(report.violation_count, 2);

    let controllers = &mut system["control_system"]["controllers"];
    controllers[0]["limits"]["alignment_tolerance_cycles"] = 0.5.into();
    controllers[1]["limits"]["alignment_tolerance_cycles"] = 1.0.into();
    let mixed = Target::from_json(system.to_string()).unwrap();
    let Err(CompileError::Native {
        error: Error::UnclockedAlignment {
            violations: mixed, ..
        },
        ..
    }) = lower(&mixed)
    else {
        panic!("only the controller with half a cycle of tolerance must refuse the sync");
    };
    assert_eq!(
        mixed,
        [violations[0].replace("tolerance_cycles of 0;", "tolerance_cycles of 0.5;")]
    );

    system["control_system"]["controllers"][0]["limits"]["alignment_tolerance_cycles"] = 1.0.into();
    lower(&Target::from_json(system.to_string()).unwrap()).unwrap();
}

#[test]
fn classical_link_slot_overflow_matches_python() {
    let program = r#"
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
                   classical.links = {"0" = {slot_bytes = 32 : i64}}} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = ["f64", "f64"], results = [], latency_min_ns = 0.0,
      latency_nominal_ns = 0.0, latency_max_ns = 0.0, mode = "bounded", submit = "eager"}
  func.func @main() {
    return
  }
}
"#;
    let accepted = program.replace("slot_bytes = 32", "slot_bytes = 40");
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["classical_link_slot_overflow"];
    type ModuleCheck = fn(&Module) -> Result<(), Error>;
    let entry_points: [ModuleCheck; 2] = [
        |module| module.schedule(&ScheduleOptions::default()),
        |module| module.run_passes(&["pulse-classical-check"]),
    ];
    for check in entry_points {
        let module = Module::read(accepted.as_bytes(), &ReadOptions::default()).unwrap();
        check(&module).unwrap();

        let module = Module::read(program.as_bytes(), &ReadOptions::default()).unwrap();
        let error = check(&module).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Compilation);
        assert_eq!(
            error.error_code().map(ErrorCode::as_str),
            expected["code"].as_str()
        );
        let raw = error
            .source()
            .unwrap()
            .downcast_ref::<NativeError>()
            .unwrap();
        assert_eq!(raw.error_code(), Some(ErrorCode::ControlSystem));
        assert!(
            raw.message
                .as_deref()
                .unwrap()
                .contains(expected["message"].as_str().unwrap())
        );
    }
}

#[cfg(feature = "macros")]
#[test]
fn resource_constrained_schedule_block_code_matches_python() {
    use cudaq_pulse::{
        BlockPolicy, BuildResult, CompileOptions, Schedule, Target, compile, kernel,
    };

    #[kernel]
    fn run() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        block(BlockPolicy::Asap, "own_schedule", None, {
            drive(&mut line, square(80, 0.1)?)?;
        })
    }

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = run(&target).unwrap();
    compile(&kernel, &CompileOptions::default()).unwrap();
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["resource_constrained_schedule_block"];
    for schedule in [Schedule::Rcp, Schedule::AlapRcp] {
        let result = compile(
            &kernel,
            &CompileOptions {
                schedule,
                ..CompileOptions::default()
            },
        );
        let Err(error) = result else {
            panic!(
                "{} should reject a kernel with its own block",
                schedule.as_str()
            );
        };
        assert_eq!(error.kind(), ErrorKind::Compilation);
        assert_eq!(
            error.error_code().map(ErrorCode::as_str),
            expected["code"].as_str()
        );
        let raw = error.source().unwrap().source().unwrap();
        let raw = raw.downcast_ref::<NativeError>().unwrap();
        assert_eq!(raw.error_code(), Some(ErrorCode::ScheduleBlock));
        assert!(error.to_string().contains("flatten_schedules=True"));
        assert_eq!(error.fix(), expected["fix"].as_str());

        let flattened = compile(
            &kernel,
            &CompileOptions {
                schedule,
                flatten_schedules: true,
                ..CompileOptions::default()
            },
        )
        .unwrap()
        .lower(&[])
        .unwrap();
        let detail = flattened.detail().unwrap();
        let [event] = detail.pulses.as_slice() else {
            panic!("expected a single drive after flattening");
        };
        assert_eq!(event.start_cycles, Some(0));
        assert_eq!(event.duration_cycles, Some(80));
    }
}

#[cfg(feature = "macros")]
#[test]
fn flattening_refuses_a_nested_block_budget_like_python() {
    use cudaq_pulse::{BlockPolicy, BuildResult, CompileOptions, Target, compile, kernel};

    #[kernel]
    fn run() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        block(BlockPolicy::Asap, "outer", None, {
            block(BlockPolicy::Asap, "own_schedule", Some(100), {
                drive(&mut line, square(80, 0.1)?)?;
            })?;
        })
    }

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = run(&target).unwrap();
    let Err(error) = compile(
        &kernel,
        &CompileOptions {
            flatten_schedules: true,
            ..CompileOptions::default()
        },
    ) else {
        panic!("flattening must retain an error for the declared duration limit");
    };
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["flatten_schedule_block_budget"];
    assert_eq!(error.kind(), ErrorKind::Compilation);
    assert_eq!(
        error.error_code().map(ErrorCode::as_str),
        expected["code"].as_str()
    );
    assert_eq!(error.fix(), expected["fix"].as_str());
    assert_eq!(error.to_string(), expected["exact_message"]);
    assert!(
        error
            .location()
            .unwrap()
            .file()
            .ends_with("timing_diagnostics.rs")
    );
}

#[cfg(feature = "macros")]
#[test]
fn kernel_limit_cycles_reports_declared_duration_error() {
    use cudaq_pulse::{BuildResult, CompileOptions, Target, compile, kernel};

    #[kernel]
    fn run() -> BuildResult<()> {
        limit_cycles(100)?;
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        drive(&mut line, square(80, 0.1)?)?;
        drive(&mut line, square(80, 0.1)?)
    }

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = run(&target).unwrap();
    let Err(error) = compile(&kernel, &CompileOptions::default()) else {
        panic!("a 160-cycle kernel must exceed its declared 100-cycle budget");
    };
    assert_eq!(error.kind(), ErrorKind::Timing);
    assert_eq!(error.error_code(), Some(ErrorCode::Timing));
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["compile_duration_budget"];
    assert_eq!(error.to_string(), expected["message"].as_str().unwrap());
    assert_eq!(error.location().is_none(), expected["location"].is_null());
    assert_eq!(
        error.fix().unwrap_or_default(),
        expected["fix"].as_str().unwrap()
    );
    assert_timing_problems(error.timing_problems(), expected);
    let problems: Vec<_> = error
        .problems()
        .map(|problem| serde_json::json!({"message": problem.message, "fix": problem.fix}))
        .collect();
    assert_eq!(serde_json::json!(problems), expected["problems"]);
}

#[cfg(feature = "macros")]
#[test]
fn classical_deadline_reports_the_authored_submission_like_python() {
    use cudaq_pulse::{
        BuildResult, ClassicalArgument, ClassicalFunction, ClassicalType, CompileOptions, Target,
        compile, kernel,
    };

    #[kernel]
    fn fixed(tight: &ClassicalFunction) -> BuildResult<()> {
        let mut line = readout_line(&qudit(0)?)?;
        let result = readout(&mut line, square(100, 0.05)?)?;
        let measurements = [result];
        let args = [ClassicalArgument::Measurements(&measurements)];
        let mut pending = submit_classical(tight, &args)?;
        wait_classical(&mut pending, None)?;
        Ok(())
    }

    #[kernel]
    fn placed(tight: &ClassicalFunction) -> BuildResult<()> {
        let mut line = readout_line(&runtime_qudit(0)?)?;
        let result = readout(&mut line, square(100, 0.05)?)?;
        let measurements = [result];
        let args = [ClassicalArgument::Measurements(&measurements)];
        let mut staged = submit_classical(tight, &args)?;
        wait_classical(&mut staged, None)?;
        Ok(())
    }

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let mut tight = ClassicalFunction::new("tight", 1000.0);
    tight.args = vec![ClassicalType::Bits(1)];
    tight.results = vec![ClassicalType::Bits(1)];
    tight.deadline_ns = Some(800.0);
    let options = CompileOptions::default();
    let fixed = compile(&fixed(&target, &tight).unwrap(), &options).unwrap_err();
    let placed = compile(&placed(&target, &tight).unwrap(), &options)
        .unwrap()
        .lower_placed(&[], &[0])
        .unwrap_err();

    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["compile_classical_deadline_location"];
    for (error, authored) in [
        (fixed, "let mut pending = submit_classical(tight, &args)?;"),
        (placed, "let mut staged = submit_classical(tight, &args)?;"),
    ] {
        assert_eq!(error.kind(), ErrorKind::Timing);
        assert_eq!(
            error.error_code().map(ErrorCode::as_str),
            expected["code"].as_str()
        );
        let problem = error.timing_problems().next().unwrap();
        assert_eq!(problem.message, expected["problems"][0]["message"]);
        let (_, python_advice) = expected["problems"][0]["fix"]
            .as_str()
            .unwrap()
            .split_once(", ")
            .unwrap();
        assert_eq!(problem.fix, format!("raise deadline_ns, {python_advice}"));
        let location = error.location().unwrap();
        assert_eq!(location.file(), file!());
        assert_eq!(
            include_str!("timing_diagnostics.rs")
                .lines()
                .nth(usize::try_from(location.line() - 1).unwrap())
                .unwrap()
                .trim(),
            authored,
        );
        assert_eq!(
            expected["location"]["source"],
            "tight.submit([result]).result()"
        );
        let raw = error.source().unwrap().source().unwrap();
        let raw = raw.downcast_ref::<NativeError>().unwrap();
        assert_eq!(raw.kind(), ErrorKind::Timing);
        assert_eq!(raw.error_code(), Some(ErrorCode::Timing));
        assert!(raw.packed_word.is_some());
    }
}

#[test]
fn schedule_duration_budget_matches_python() {
    let program = br#"
module @run {
  func.func @main(%line: !pulse.drive_line, %tone: !pulse.tone) {
    %width = arith.constant 80 : i64
    %amplitude = arith.constant 0.1 : f64
    %phase = arith.constant 0.0 : f64
    %square = pulse.square %width, %amplitude, %phase : i64, f64, f64 -> !pulse.waveform
    %line1, %tone1 = pulse.drive %line, %square, %tone :
      !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %line2, %tone2 = pulse.drive %line1, %square, %tone1 :
      !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
"#;
    let module = Module::read(program, &ReadOptions::default()).unwrap();
    module
        .set_attributes(
            "{pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, \
             controllers = [#pulse.controller<max_duration_cycles = 100>]>}",
        )
        .unwrap();
    let schedule = ScheduleOptions::default();
    let error = module.schedule(&schedule).unwrap_err();
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["compile_duration_budget"];
    assert_eq!(expected["kind"], "TimingError");
    assert_eq!(error.kind(), ErrorKind::Timing);
    assert_eq!(
        error.error_code().map(ErrorCode::as_str),
        expected["code"].as_str()
    );
    assert_eq!(error.to_string(), expected["message"].as_str().unwrap());
    assert_eq!(error.location().is_none(), expected["location"].is_null());
    assert_timing_problems(error.timing_problems(), expected);
    let raw = error
        .source()
        .unwrap()
        .downcast_ref::<NativeError>()
        .unwrap();
    assert_eq!(raw.kind(), ErrorKind::Timing);
    assert_eq!(raw.error_code(), Some(ErrorCode::Timing));
    assert!(
        raw.message
            .as_deref()
            .unwrap()
            .starts_with("pulse scheduling failed\n")
    );

    let controller_limit = r#"{pulse.program_limits = [{controller = 0 : i64,
        cycles = 100 : i64, name = "controllers[0]", duration = "100 ns"}]}"#;
    let module = Module::read(program, &ReadOptions::default()).unwrap();
    module.schedule(&schedule).unwrap();
    module.set_attributes(controller_limit).unwrap();
    let error = module.check_program_limits(0).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Compilation);
    assert_eq!(error.error_code(), Some(ErrorCode::LimitExceeded));
    assert!(error.to_string().contains("max_program_duration"));
    assert_eq!(error.timing_problems().count(), 0);
}
