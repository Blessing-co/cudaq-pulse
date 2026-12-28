// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]
#![expect(
    clippy::mutable_key_type,
    reason = "QuditHandle identity uses the immutable system definition and physical carrier"
)]

use std::{collections::HashMap, sync::OnceLock};

use cudaq_pulse::{
    Argument, BuildError, BuildResult, CompileError, CompileOptions, EventKind, IrLevel, Param,
    Schedule, Target, compile, kernel,
    system::{Problem, ProblemKind, QuantumSystem, QuditHandle, Register, RegisterCompileError},
};
use serde_json::{Value, json};

#[test]
fn caller_supplied_mismatch_problems_follow_python_display() {
    let oracle: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap();
    let expected = &oracle["custom_frontend_diagnostic"];
    let problem = Problem {
        path: "readout.gain".into(),
        kind: ProblemKind::Invalid,
        message: "expected a positive gain".into(),
        value: None,
        fix: Some("use a gain above zero".into()),
    };
    for (case, problems) in [("plain", vec![]), ("with_problems", vec![problem])] {
        let error = RegisterCompileError::MismatchDiagnostic {
            message: "calibration could not be applied".into(),
            problems: problems.clone(),
        };
        assert_eq!(error.to_string(), expected[case]);
        assert_eq!(error.problems(), problems.as_slice());
    }
}

#[kernel]
fn pair(first_cycles: i64) -> BuildResult<()> {
    let first = runtime_qudit(0)?;
    let second = runtime_qudit(1)?;
    let mut first_output = drive_line(&first)?;
    let mut second_output = drive_line(&second)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    drive(&mut first_output, square(first_cycles, amplitude.expr())?)?;
    drive(&mut second_output, square(60, 0.25)?)
}

#[kernel]
fn fixed(carrier: i64) -> BuildResult<()> {
    let qubit = qudit(carrier)?;
    let mut output = drive_line(&qubit)?;
    drive(&mut output, square(40, 0.2)?)
}

#[kernel]
fn captured_pair<'host>(
    first: QuditHandle<'host>,
    next: &HashMap<QuditHandle<'host>, QuditHandle<'host>>,
) -> BuildResult<()> {
    let second = next[&first];
    let mut first_output = drive_line(&bound_qudit(first)?)?;
    let mut second_output = drive_line(&bound_qudit(second)?)?;
    drive(&mut first_output, square(40, 0.2)?)?;
    drive(&mut second_output, square(60, 0.25)?)
}

#[test]
fn captured_handles_infer_one_system_and_reject_mixed_targets()
-> Result<(), Box<dyn std::error::Error>> {
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let equal_system = QuantumSystem::from_spec("transmon_surface17")?;
    let first = system.qudit_handle(0)?;
    let second = equal_system.qudit_handle(1)?;
    let next = HashMap::from([(equal_system.qudit_handle(0)?, second)]);
    assert_eq!(next[&first], second);
    let register = Register::from_qudits([first, next[&first]])?;
    assert_eq!(register.carriers(), [0, 1]);
    let options = CompileOptions::default();
    let program = register
        .compile(|target| captured_pair(target, first, &next), &options)?
        .lower(&[])?;
    let mut drives: Vec<_> = program
        .events(10)?
        .root_events()
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::Timed {
                kind,
                qudit: Some(carrier),
                duration_cycles: Some(duration),
                ..
            } if kind == "drive" => Some((*carrier, *duration)),
            _ => None,
        })
        .collect();
    drives.sort_unstable();
    assert_eq!(drives, [(0, 40), (1, 60)]);

    let other = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "layout": [2, 0, 1],
    }))?;
    let foreign = other.qudit_handle(0)?;
    assert!(matches!(
        Register::from_qudits([first, foreign]),
        Err(RegisterCompileError::MixedSystems { .. })
    ));
    assert!(matches!(
        Register::from_qudits([]),
        Err(RegisterCompileError::NoQudits)
    ));
    assert!(matches!(
        captured_pair(&other.target()?, first, &next),
        Err(BuildError::QuantumSystemMismatch { carrier: 0, .. })
    ));
    let foreign_capture = HashMap::from([(first, foreign)]);
    assert!(matches!(
        register.compile(
            |target| captured_pair(target, first, &foreign_capture),
            &options
        ),
        Err(RegisterCompileError::Record(
            BuildError::QuantumSystemMismatch { carrier: 2, .. }
        ))
    ));
    Ok(())
}

#[test]
fn register_target_problem_metadata_matches_python() {
    let oracle: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap();
    let expected = &oracle["inferred_system_missing"];
    let Err(error) = Register::from_qudits([]) else {
        panic!("target inference needs a qudit");
    };
    assert!(matches!(error, RegisterCompileError::NoQudits));
    assert_eq!(expected["kind"], "NoQuantumSystemError");
    assert_eq!(error.location().is_none(), expected["location"].is_null());
    assert!(error.problems().is_empty());
    assert_eq!(expected["problems"], json!([]));
    let python = expected["exact_message"].as_str().unwrap();
    let rust = error.to_string();
    for message in [python, rust.as_str()] {
        assert!(message.contains("pass handles of a quantum system"));
    }
    assert!(python.contains("called without qudit handles"));
    assert!(python.contains("compile it for one with cudaq_pulse.compile(k, quantum_system=qs)"));
    assert_eq!(
        rust,
        "Register::from_qudits() needs at least one qudit handle to infer a quantum \
         system: pass handles of a quantum system, or compile the kernel with an explicit target"
    );

    let system = QuantumSystem::from_spec("transmon_surface17").unwrap();
    let other = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "layout": [2, 0, 1],
    }))
    .unwrap();
    let Err(error) = Register::from_qudits([
        system.qudit_handle(0).unwrap(),
        other.qudit_handle(0).unwrap(),
    ]) else {
        panic!("a register must have one quantum system");
    };
    let expected = &oracle["inferred_system_mismatch"];
    let RegisterCompileError::MixedSystems {
        expected: first,
        found: second,
        expected_layout: first_layout,
        found_layout: second_layout,
    } = &error
    else {
        panic!("expected one mixed-system diagnostic");
    };
    assert_eq!(
        (first.as_str(), second.as_str()),
        (system.name(), other.name())
    );
    assert_eq!(first_layout, system.layout());
    assert_eq!(second_layout, other.layout());
    assert_eq!(expected["kind"], "QuantumSystemMismatchError");
    assert_eq!(error.location().is_none(), expected["location"].is_null());
    assert!(error.problems().is_empty());
    assert_eq!(expected["problems"], json!([]));
    let python = expected["exact_message"].as_str().unwrap();
    let rust = error.to_string();
    assert_eq!(
        rust.strip_prefix("Register::from_qudits()").unwrap(),
        python.strip_prefix("with_two_systems()").unwrap()
    );

    #[kernel]
    fn with_foreign_handle<'host>(handle: QuditHandle<'host>) -> BuildResult<()> {
        let qudit = bound_qudit(handle)?;
        let mut output = drive_line(&qudit)?;
        drive(&mut output, square(40, 0.2)?)
    }

    let expected = &oracle["bound_system_mismatch"];
    let register = Register::from_qudits([system.qudit_handle(0).unwrap()]).unwrap();
    let handle = other.qudit_handle(0).unwrap();
    let error = register
        .compile(
            |target| with_foreign_handle(target, handle),
            &CompileOptions::default(),
        )
        .unwrap_err();
    let RegisterCompileError::Record(build) = &error else {
        panic!("expected an incompatible qudit handle during recording");
    };
    let BuildError::QuantumSystemMismatch {
        system: name,
        carrier,
        target_system,
        ..
    } = build
    else {
        panic!("expected a quantum system mismatch from the bound qudit");
    };
    assert_eq!(expected["kind"], "QuantumSystemMismatchError");
    assert_eq!(name, handle.system().name());
    assert_eq!(*carrier, handle.carrier());
    assert_eq!(target_system.as_deref(), Some(system.name()));
    let python = expected["exact_message"].as_str().unwrap();
    assert!(python.contains(&format!("qudit {carrier} of {name}")));
    assert!(python.contains(&format!("the kernel compiles for {}", system.name())));
    assert!(python.contains(&format!("take the handle from {}", system.name())));
    assert!(build.error_code().is_none());
    assert!(expected["code"].is_null());
    assert!(error.problems().is_empty());
    assert_eq!(expected["problems"], json!([]));
    assert_eq!(
        build.to_string(),
        format!(
            "bound_qudit(): qudit {carrier} of {name} differs from the kernel's compile target \
             '{}': take the handle from the quantum system the kernel was compiled for",
            system.name()
        )
    );
    let location = error.location().unwrap();
    assert!(expected["location"].is_object());
    assert_eq!(build.location(), Some(location));
    assert_eq!(location.file(), file!());
    assert_eq!(
        include_str!("register_target_inference.rs")
            .lines()
            .nth(usize::try_from(location.line() - 1).unwrap())
            .unwrap()
            .trim(),
        "let qudit = bound_qudit(handle)?;"
    );

    let assertion_line = line!() + 3;
    #[kernel]
    fn asserted(rounds: i64) {
        assert!(rounds > 0, "need a positive round count");
    }
    let error = register
        .compile(|target| asserted(target, 0), &CompileOptions::default())
        .unwrap_err();
    let location = error.location().unwrap();
    assert_eq!(
        (location.file(), location.line()),
        (file!(), assertion_line)
    );

    let Err(error) = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "layout": [999],
    })) else {
        panic!("an out-of-range carrier must report a target problem");
    };
    let problems = error.problems().to_vec();
    assert!(!problems.is_empty());
    assert_eq!(
        RegisterCompileError::Target(error).problems(),
        problems.as_slice()
    );
}

#[test]
fn register_infers_its_target_and_preserves_carrier_order() {
    let system = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "layout": [2, 0, 1],
    }))
    .unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let inferred = {
        let register = system.register(&[0, 1]).unwrap();
        assert_eq!(register.carriers(), [2, 0]);
        register
            .compile(|target| pair(target, 40), &options)
            .unwrap()
    };
    let argument = [Argument::Float(0.125)];
    let actual = inferred.lower(&argument).unwrap();

    let target = system.target().unwrap();
    let explicit = compile(&pair(&target, 40).unwrap(), &options).unwrap();
    let expected = explicit.lower_placed(&argument, &[2, 0]).unwrap();
    assert_eq!(
        actual.mlir(IrLevel::Pulse).unwrap(),
        expected.mlir(IrLevel::Pulse).unwrap()
    );

    let events = actual.events(10).unwrap();
    let mut drives: Vec<_> = events
        .root_events()
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::Timed {
                kind,
                qudit: Some(carrier),
                duration_cycles: Some(duration),
                ..
            } if kind == "drive" => Some((*duration, *carrier)),
            _ => None,
        })
        .collect();
    drives.sort_unstable();
    assert_eq!(drives, [(40, 2), (60, 0)]);
}

#[test]
fn register_infers_a_target_for_a_fixed_carrier_kernel() {
    let system = QuantumSystem::from_spec("transmon_surface17").unwrap();
    let register = system.register(&[0, 1]).unwrap();
    let options = CompileOptions::default();
    let recorded = register
        .compile(|target| fixed(target, 2), &options)
        .unwrap();
    let scheduled = recorded.lower(&[]).unwrap();

    let target = system.target().unwrap();
    let expected = compile(&fixed(&target, 2).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    assert_eq!(
        scheduled.mlir(IrLevel::Pulse).unwrap(),
        expected.mlir(IrLevel::Pulse).unwrap()
    );
}

#[test]
fn register_reports_recording_placement_and_target_mismatch() {
    static OTHER: OnceLock<Target> = OnceLock::new();
    let system = QuantumSystem::from_spec("transmon_surface17").unwrap();
    let register = system.register(&[0]).unwrap();
    let options = CompileOptions::default();

    assert!(matches!(
        register.compile(|target| fixed(target, -1), &options),
        Err(RegisterCompileError::Record(BuildError::InvalidInput(_)))
    ));
    assert!(matches!(
        register.compile(|target| pair(target, 40), &options),
        Err(RegisterCompileError::Compile(CompileError::CarrierCount {
            expected: 2,
            found: 1
        }))
    ));
    let other = OTHER.get_or_init(|| system.target().unwrap());
    assert!(matches!(
        register.compile(|_| fixed(other, 0), &options),
        Err(RegisterCompileError::TargetMismatch)
    ));
}
