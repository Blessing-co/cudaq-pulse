// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{error::Error as _, panic::Location};

use cudaq_pulse::{
    BuildResult, CompileError, CompileOptions, DiagnosticProblem, Error, ErrorCode, ErrorKind,
    FrontendDiagnostic, LoadOptions, LoadValue, NativeError, Param, ProblemLocation, Target,
    compile, kernel, load,
    system::{Problem, ProblemKind},
};
use serde_json::{Value, json};

const TARGET: &str = include_str!("../../../tests/parity/targets/transmon_surface17.json");
const TIMED: &str = include_str!("../../../tests/parity/fixtures/load_timed.mlir");
const WIDTH: &[u8] = include_bytes!("../../../tests/parity/fixtures/load_width.mlir");
const ORACLE: &str = include_str!("../../../tests/parity/fixtures/frontend_diagnostics.json");

#[test]
fn controller_limit_entries_match_python() {
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let cases = ["controller_timing_entries", "controller_routing_entries"]
        .into_iter()
        .flat_map(|group| oracle[group].as_array().unwrap());
    for case in cases {
        let error = Error::ControllerLimit {
            violations: serde_json::from_value(case["violations"].clone()).unwrap(),
        };
        assert_eq!(
            json!(error.controller_limits_exceeded()),
            case["entries"],
            "{}",
            case["id"],
        );
    }
}

#[test]
fn controller_limit_accepts_supplied_entries() {
    use cudaq_pulse::compiler::ScheduleLimitViolation;

    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let case = &oracle["controller_timing_entries"][0];
    let violations: Vec<String> = serde_json::from_value(case["violations"].clone()).unwrap();
    let original = Error::ControlSystemLimit {
        violations: violations.clone(),
    };
    let mut custom = ScheduleLimitViolation::unclassified();
    custom.limit = Some("trigger_window".into());
    custom.count = 3;
    let mut entries = original.controller_limits_exceeded();
    entries.insert(0, custom);
    let supplied = CompileError::ControllerLimitWithEntries {
        violations,
        system: true,
        entries: entries.clone(),
    };

    assert_eq!(supplied.kind(), ErrorKind::ControllerLimit);
    assert_eq!(supplied.error_code(), Some(ErrorCode::ControllerLimit));
    assert_eq!(supplied.to_string(), original.to_string());
    assert_eq!(supplied.controller_limits_exceeded().unwrap(), entries);
    assert_eq!(json!(entries[1..]), case["entries"]);
}

#[test]
fn supplied_diagnostic_displays_problems_like_python() {
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["custom_frontend_diagnostic"];
    let problem = Problem {
        path: "readout.gain".into(),
        kind: ProblemKind::Invalid,
        message: "expected a positive gain".into(),
        value: None,
        fix: Some("use a gain above zero".into()),
    };
    for (name, problems) in [("plain", vec![]), ("with_problems", vec![problem])] {
        let error = Error::Diagnostic {
            kind: ErrorKind::Execution,
            message: "calibration could not be applied".into(),
            problems: problems.clone(),
        };
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert_eq!(error.to_string(), expected[name].as_str().unwrap());
        assert!(error.problems().eq(problems));
    }
}

#[test]
fn caller_supplied_compilation_diagnostic_preserves_suggestions() {
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["caller_supplied_compilation_diagnostic"];
    let mut suggestion = FrontendDiagnostic::new("unknown pulse op: drve");
    suggestion.code = Some(ErrorCode::UnknownName);
    suggestion.fix = "did you mean drive()?".into();
    suggestion.did_you_mean = Some("drive".into());
    let mut misspelling = FrontendDiagnostic::new("unknown pulse op: drve");
    misspelling.misspelled = Some("drve".into());
    let mut timing = FrontendDiagnostic::new("unknown schedule policy: aspa");
    timing.fix = "use asap".into();
    timing.did_you_mean = Some("asap".into());
    timing.misspelled = Some("aspa".into());

    for (name, kind, diagnostic) in [
        ("suggestion_only", ErrorKind::Compilation, suggestion),
        ("misspelling_only", ErrorKind::Compilation, misspelling),
        ("timing", ErrorKind::Timing, timing),
    ] {
        let error = CompileError::from(Error::from_diagnostic(kind, diagnostic));
        let diagnostic = error.diagnostic().unwrap();
        assert_eq!(error.kind(), kind, "{name}");
        assert!(error.location().is_none(), "{name}");
        assert_eq!(
            json!({
                "code": error.error_code().map(ErrorCode::as_str),
                "exact_message": error.to_string(),
                "fix": diagnostic.fix,
                "did_you_mean": diagnostic.did_you_mean,
                "misspelled": diagnostic.misspelled,
            }),
            expected[name],
            "{name}"
        );
    }
}

#[test]
fn caller_supplied_unsupported_diagnostic_prefers_first_located_problem() {
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["caller_supplied_unsupported_diagnostic"];
    let unlocated = Problem {
        path: "controller".into(),
        kind: ProblemKind::Invalid,
        message: "a controller is required".into(),
        value: None,
        fix: None,
    };
    let located = DiagnosticProblem {
        problem: Problem {
            path: "routes".into(),
            kind: ProblemKind::Invalid,
            message: "unknown route".into(),
            value: None,
            fix: Some("choose a configured route".into()),
        },
        location: Some(ProblemLocation {
            file: "layout.py".into(),
            line: Some(7),
            column: Some(3),
            source: "route = unknown".into(),
        }),
    };
    let file_only = DiagnosticProblem {
        problem: Problem {
            path: "devices".into(),
            kind: ProblemKind::Unsupported,
            message: "unsupported device".into(),
            value: None,
            fix: None,
        },
        location: Some(ProblemLocation {
            file: "later.py".into(),
            line: None,
            column: None,
            source: String::new(),
        }),
    };
    let mut column_without_line = file_only.clone();
    column_without_line.location.as_mut().unwrap().column = Some(3);
    for (name, problems) in [
        ("no_problems", vec![]),
        ("file_only", vec![file_only.clone()]),
        ("column_without_line", vec![column_without_line]),
        ("first_located", vec![unlocated.into(), located, file_only]),
    ] {
        let mut diagnostic = FrontendDiagnostic::new("routing is unavailable");
        diagnostic.problems = problems.clone();
        let error = Error::from_diagnostic(ErrorKind::Unsupported, diagnostic);
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{name}");
        assert!(error.error_code().is_none(), "{name}");
        assert!(
            error
                .problems()
                .eq(problems.into_iter().map(|entry| entry.problem))
        );
        let location = error.located_problem().map(|entry| {
            let location = entry.location.as_ref().unwrap();
            json!({
                "file": location.file,
                "line": location.line,
                "column": location.column,
                "source": location.source,
                "path": entry.problem.path,
            })
        });
        assert_eq!(
            json!({"exact_message": error.to_string(), "location": location}),
            expected[name],
            "{name}"
        );
        if name == "first_located" {
            let compilation = CompileError::Native {
                error,
                location: Some(Location::caller()),
            };
            assert_eq!(
                compilation.located_problem().unwrap().problem.path,
                "routes"
            );
            assert_eq!(
                compilation.to_string(),
                expected[name]["exact_message"].as_str().unwrap()
            );
        }
    }
}

fn assert_diagnostic(case: &str, kind: ErrorKind, code: Option<ErrorCode>, message: &str) {
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle[case];
    let expected_kind = match expected["kind"].as_str().unwrap() {
        "CompilationError" => ErrorKind::Compilation,
        "TypeError" => ErrorKind::InvalidType,
        "InvalidValueError" => ErrorKind::InvalidValue,
        other => panic!("unexpected Python diagnostic kind {other}"),
    };
    assert_eq!(kind, expected_kind, "{case}");
    assert_eq!(
        code.map(ErrorCode::as_str),
        expected["code"].as_str(),
        "{case}"
    );
    if let Some(expected) = expected["message"].as_str() {
        assert!(message.contains(expected), "{case}: {message:?}");
    }
    if let Some(expected) = expected["exact_message"].as_str() {
        assert_eq!(message, expected, "{case}");
    }
}

#[test]
fn compile_argument_kind_matches_python() {
    let target = Target::from_json(TARGET).unwrap();
    #[kernel]
    fn rabi() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let shape = square(40, amplitude.expr())?;
        drive(&mut line, shape)
    }
    let kernel = rabi(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let error = compiled.lower(&[]).unwrap_err();
    assert_diagnostic(
        "compile_missing_value",
        error.kind(),
        error.error_code(),
        &error.to_string(),
    );
}

#[test]
fn load_diagnostic_kinds_and_codes_match_python() {
    let target = Target::from_json(TARGET).unwrap();
    let options = LoadOptions::new("round", target.clock_ghz(), 2);
    let duplicate = load(TIMED.as_bytes(), &target, &[0, 0], &options).unwrap_err();
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    assert_eq!(
        oracle["load_duplicate_carrier"].get("location"),
        Some(&Value::Null)
    );
    assert!(duplicate.location().is_none());
    assert_eq!(
        duplicate.problems().count(),
        oracle["load_duplicate_carrier"]["problems"]
            .as_array()
            .unwrap()
            .len()
    );
    assert_diagnostic(
        "load_duplicate_carrier",
        duplicate.kind(),
        duplicate.error_code(),
        &duplicate.to_string(),
    );

    let options = LoadOptions {
        entry: "missing",
        ..options
    };
    let missing = load(TIMED.as_bytes(), &target, &[0, 1], &options).unwrap_err();
    assert_diagnostic(
        "load_missing_entry",
        missing.kind(),
        missing.error_code(),
        &missing.to_string(),
    );
    let raw = missing
        .source()
        .unwrap()
        .downcast_ref::<NativeError>()
        .unwrap();
    assert_eq!(raw.kind(), ErrorKind::InvalidValue);
    assert_eq!(raw.error_code(), Some(ErrorCode::WrongArgument));
    assert_eq!(
        raw.message.as_deref(),
        oracle["load_missing_entry"]["exact_message"].as_str()
    );

    let overlapping = TIMED
        .replace("start_cycles = 16 : i64", "start_cycles = 0 : i64")
        .replace(
            "%db1, %tb1 = pulse.drive %db, %w, %tb",
            "%db1, %tb1 = pulse.drive %da1, %w, %ta1",
        );
    let options = LoadOptions {
        entry: "round",
        ..options
    };
    let overlap = load(overlapping.as_bytes(), &target, &[0, 1], &options).unwrap_err();
    assert_diagnostic(
        "load_overlapping_events",
        overlap.kind(),
        overlap.error_code(),
        &overlap.to_string(),
    );

    let values = [("width", LoadValue::Integer(16))];
    let options = LoadOptions {
        entry: "shot",
        values: &values,
        ..options
    };
    let unscheduled = load(WIDTH, &target, &[0, 1], &options).unwrap_err();
    assert_diagnostic(
        "load_unscheduled_entry",
        unscheduled.kind(),
        unscheduled.error_code(),
        &unscheduled.to_string(),
    );
}

#[test]
fn target_diagnostic_kind_preserves_the_json_error() {
    let error = Target::from_json("{").unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidValue);
    assert!(
        error
            .source()
            .unwrap()
            .downcast_ref::<serde_json::Error>()
            .is_some()
    );

    let error = Target::from_json(r#"{"format":"cudaq-pulse.target/0"}"#).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
}
