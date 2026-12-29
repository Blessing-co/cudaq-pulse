// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, ClassicalArgument, ClassicalFunction, ClassicalType, CompileError, CompileOptions,
    Error, ErrorCode, ErrorKind, Scheduled, Target, classical_cost, compile,
    controller::{
        ControllerProcessors, ControllerUsage, FunctionCost, LimitExceeded, LinkUsage, OpClass,
        OpCounts, OpCycles, OperationObservations, Processor, UsageReport,
    },
    kernel,
};
use serde_json::{Value, json};

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/parity/controller_function_cost.json"
    ))
    .unwrap()
}

fn assert_usage_records(usage: &ControllerUsage, expected: &Value) {
    let controllers: Vec<_> = usage.controllers().collect();
    let expected = expected.as_array().unwrap();
    assert_eq!(controllers.len(), expected.len());
    for (controller, expected) in controllers.iter().zip(expected) {
        let processors = expected["processors"].as_array().unwrap();
        assert_eq!(controller.processors.len(), processors.len());
        for (processor, expected) in controller.processors.iter().zip(processors) {
            assert_eq!(
                processor.processor_configuration().unwrap().as_dict(),
                expected["configuration"]
            );
            assert_eq!(processor.to_string(), expected["display"]);
        }
        assert_eq!(controller.to_string(), expected["display"]);
    }
}

fn profile(row: &Value) -> FunctionCost {
    let ops = row["ops"].as_object().unwrap().iter().fold(
        OpCounts::default(),
        |ops, (operation, count)| {
            ops.replace(
                OpClass::from_name(operation).unwrap(),
                count.as_u64().unwrap(),
            )
            .unwrap()
        },
    );
    FunctionCost {
        name: row["name"].as_str().unwrap().to_owned(),
        ops,
        size: row["size"].as_u64().unwrap(),
        local_count: row["local_count"].as_u64().unwrap(),
        loop_count: row["loop_count"].as_u64().unwrap(),
        helpers: serde_json::from_value(row["helpers"].clone()).unwrap(),
        violations: serde_json::from_value(row["violations"].clone()).unwrap(),
        iteration_count: row["iteration_count"].as_u64().unwrap(),
        unrolled_size: row["unrolled_size"].as_u64().unwrap(),
        uses: row["uses"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(operation, source)| {
                (
                    OpClass::from_name(operation).unwrap(),
                    source.as_str().unwrap().to_owned(),
                )
            })
            .collect(),
    }
}

fn scheduled(control: &Value) -> Scheduled {
    scheduled_with(control, "accumulate")
}

fn scheduled_with(control: &Value, second_name: &str) -> Scheduled {
    let target = processor_target(control);
    let kernel = two_calls(
        &target,
        &declaration("accumulate", 240.0),
        &declaration(second_name, 240.0),
        false,
    )
    .unwrap();
    compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
}

fn processor_target(control: &Value) -> Target {
    let mut target: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    target["control_system"] = control.clone();
    Target::from_json(target.to_string()).unwrap()
}

fn declaration(name: &str, latency_ns: f64) -> ClassicalFunction {
    let mut function = ClassicalFunction::new(name, latency_ns);
    function.args = vec![ClassicalType::I64];
    function.results = vec![ClassicalType::I64];
    function
}

#[kernel]
fn two_calls(
    first_function: &ClassicalFunction,
    second_function: &ClassicalFunction,
    placed: bool,
) -> BuildResult<()> {
    let first_values = [5_i64.into()];
    let second_values = [6_i64.into()];
    let first_args = [ClassicalArgument::Numbers(&first_values)];
    let second_args = [ClassicalArgument::Numbers(&second_values)];
    let mut first = submit_classical(first_function, &first_args)?;
    let mut second = submit_classical(second_function, &second_args)?;
    wait_classical(&mut first, None)?;
    wait_classical(&mut second, None)?;
    let q = if placed { runtime_qudit(0)? } else { qudit(0)? };
    let mut line = drive_line(&q)?;
    let pulse = square(20, 0.1)?;
    drive(&mut line, pulse)
}

#[test]
fn checked_lowering_reports_classical_costs_in_python_order() {
    #[classical_cost(estimate_cost)]
    fn estimate(mut value: i64) -> i64 {
        for _ in 0..5 {
            value += 1;
        }
        value
    }

    let costs = [estimate_cost()];
    let function = declaration("estimate", 100.0);
    let reference = fixture();
    for (name, case) in reference["checked_lowering"].as_object().unwrap() {
        let target = processor_target(&case["control_system"]);
        for placed in [false, true] {
            let carriers: &[i64] = if placed { &[0] } else { &[] };
            let kernel = two_calls(&target, &function, &function, placed).unwrap();
            let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
            let ordinary = compiled.lower_placed(&[], carriers).unwrap();
            let usage = ordinary.controller_usage_with_costs(&[], &costs).unwrap();
            assert_eq!(
                usage.processors[0]
                    .processor_configuration()
                    .unwrap()
                    .as_dict(),
                case["processor_configuration"]
            );
            let lower = |costs: &[FunctionCost]| {
                if placed {
                    compiled.lower_placed_with_controller_costs(&[], carriers, costs)
                } else {
                    compiled.lower_with_controller_costs(&[], costs)
                }
            };
            let result = lower(&costs);
            if name == "accepted" {
                result.unwrap();
                assert!(matches!(
                    lower(&[]),
                    Err(CompileError::MissingClassicalCosts { functions }) if functions == ["estimate"]
                ));
            } else {
                let error = result.unwrap_err();
                assert_eq!(error.kind(), ErrorKind::ControllerLimit);
                let expected = &case["diagnostic"];
                assert_eq!(expected["kind"], "ControllerLimitError");
                assert_eq!(error.to_string(), expected["exact_message"]);
                assert_eq!(
                    error.error_code().map(ErrorCode::as_str),
                    expected["code"].as_str()
                );
                assert_eq!(error.location().is_none(), expected["location"].is_null());
                assert_eq!(error.controller_usage(), Some(&usage));
                let grouped = json!(error.controller_limits_exceeded().unwrap());
                let exceeded = error.controller_usage().unwrap().limits_exceeded().unwrap();
                let expected = expected["exceeded"].as_array().unwrap();
                let grouped = grouped.as_array().unwrap();
                assert_eq!(grouped.len(), expected.len());
                for (row, reference) in grouped.iter().zip(expected) {
                    for key in ["where", "limit", "line", "count", "unit", "cycle"] {
                        assert_eq!(row[key], reference[key], "{key}");
                    }
                    for key in ["value", "bound"] {
                        assert_eq!(row[key].as_f64(), reference[key].as_f64(), "{key}");
                    }
                }
                assert_eq!(exceeded.len(), expected.len());
                for (row, reference) in exceeded.iter().zip(expected) {
                    assert_eq!(row.location, reference["where"]);
                    assert_eq!(row.limit, reference["limit"]);
                    assert_eq!(Some(row.value), reference["value"].as_f64());
                    assert_eq!(Some(row.most), reference["bound"].as_f64());
                    assert_eq!(row.unit, reference["unit"]);
                    assert_eq!(reference["count"], 1);
                    assert!(reference["line"].is_null());
                    assert!(reference["cycle"].is_null());
                }
                let CompileError::ControllerUsageLimit { violations, .. } = error else {
                    panic!("expected a structured controller-limit error");
                };
                assert_eq!(json!(violations), case["violations"]);
                assert!(matches!(
                    lower(&[]),
                    Err(CompileError::ControllerUsageLimit { .. })
                ));

                let unchecked = compile(
                    &kernel,
                    &CompileOptions {
                        check_program_limits: false,
                        ..CompileOptions::default()
                    },
                )
                .unwrap();
                let scheduled = unchecked
                    .lower_placed_with_controller_costs(&[], carriers, &costs)
                    .unwrap();
                assert!(scheduled.check_controller_costs(&costs).is_err());
            }
            assert_limit_records(&usage.limits_exceeded().unwrap(), &case["exceeded"], name);
            let function = &usage.processors[0].functions[0];
            let cost = function.static_cost.as_ref().unwrap();
            assert_eq!(
                cost.compute_cycles,
                u128::from(case["compute_cycles"].as_u64().unwrap())
            );
            assert_eq!(cost.compute_ns, case["compute_ns"].as_f64().unwrap());
            assert_eq!(function.static_slack_ns(), case["slack_ns"].as_f64());
            assert_eq!(cost.op_count, case["op_count"].as_u64().unwrap());
            assert_eq!(
                cost.state_bytes,
                u128::from(case["state_bytes"].as_u64().unwrap())
            );
        }
    }
}

#[test]
fn unanalyzable_classical_cost_supports_typed_processor_refusal() {
    #[kernel]
    fn source_only_call(callback: &ClassicalFunction) -> BuildResult<()> {
        let values = [1_i64.into()];
        let mut pending = submit_classical(callback, &[ClassicalArgument::Numbers(&values)])?;
        wait_classical(&mut pending, None)?;
        let mut line = drive_line(&qudit(0)?)?;
        drive(&mut line, square(20, 0.1)?)
    }

    let reference = fixture();
    let case = &reference["source_only_lowering"];
    let mut control = case["control_system"].clone();
    let cost = profile(&case["profile"]);
    assert!(!cost.runs_on_processor());
    let costs = &[cost];
    let callback = declaration("source_only", 100.0);
    let target = processor_target(&control);
    let kernel = source_only_call(&target, &callback).unwrap();
    let error = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower_with_controller_costs(&[], costs)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert_eq!(
        error.error_code().map(ErrorCode::as_str),
        case["code"].as_str()
    );
    assert_eq!(error.to_string(), case["exact_message"]);
    let usage = error.controller_usage().unwrap();
    assert_eq!(json!(usage.violations().unwrap()), case["violations"]);

    control["controllers"][0]["limits"]["processors"][0]["fixed_cost_only"] = json!(false);
    let target = processor_target(&control);
    let kernel = source_only_call(&target, &callback).unwrap();
    let accepted = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower_with_controller_costs(&[], costs)
        .unwrap();
    let usage = accepted.controller_usage_with_costs(&[], costs).unwrap();
    assert_eq!(
        json!(usage.violations().unwrap()),
        case["accepted_violations"]
    );
}

#[test]
fn static_processor_feasibility_matches_python() {
    let reference = fixture();
    let profiles = [
        profile(&reference["cases"]["rolled"]["profile"]),
        profile(&reference["dynamic_profile"]),
    ];
    for (name, case) in reference["feasibility"].as_object().unwrap() {
        let program = scheduled_with(&case["control_system"], "dynamic");
        let usage = program.controller_usage_with_costs(&[], &profiles).unwrap();
        let processor = &usage.processors[0];
        let classes: Vec<_> = processor
            .unsupported_operations
            .iter()
            .map(|kind| kind.name())
            .collect();
        assert_eq!(json!(classes), case["unsupported"], "{name}");
        assert_eq!(
            processor.fixed_cost_only,
            case["fixed_cost_only"].as_bool().unwrap(),
            "{name}"
        );
        assert_eq!(
            processor.supports_loops(),
            case["loops"].as_bool().unwrap(),
            "{name}"
        );
        assert_eq!(
            json!(usage.processor_static_violations()),
            case["violations"],
            "{name}"
        );
        assert!(usage.limits_exceeded().unwrap().is_empty(), "{name}");
        assert!(
            program
                .controller_usage(&[])
                .unwrap()
                .processor_static_violations()
                .is_empty()
        );
    }
}

#[test]
fn mixed_controller_diagnostics_match_python_report_order() {
    let reference = fixture();
    let case = &reference["mixed_report"];
    let profiles = [
        profile(&reference["cases"]["rolled"]["profile"]),
        profile(&reference["dynamic_profile"]),
    ];
    let program = scheduled_with(&case["control_system"], "dynamic");
    let mut usage = program.controller_usage_with_costs(&[], &profiles).unwrap();
    let [link] = usage.links.as_mut_slice() else {
        panic!("expected one link for both calls");
    };
    link.slots = serde_json::from_value(case["slots"].clone()).unwrap();
    link.slot_bytes = serde_json::from_value(case["slot_bytes"].clone()).unwrap();

    let controllers = usage
        .controllers()
        .map(|controller| {
            let indices = controller
                .processors
                .iter()
                .map(|row| row.processor)
                .collect::<Vec<_>>();
            json!([controller.controller, controller.model, indices])
        })
        .collect::<Vec<_>>();
    assert_eq!(json!(controllers), case["controllers"]);
    assert_usage_records(&usage, &case["usage_records"]);
    assert_eq!(usage.to_string(), case["display"]);
    assert_eq!(json!(usage.violations().unwrap()), case["violations"]);
    assert!(!usage.within_limits().unwrap());
    assert_limit_records(
        &usage.limits_exceeded().unwrap(),
        &case["exceeded"],
        "mixed report",
    );
    let off_board = &case["without_processors"];
    let program = scheduled_with(&off_board["control_system"], "dynamic");
    let usage = program.controller_usage_with_costs(&[], &profiles).unwrap();
    assert_eq!(
        json!(usage.off_board_functions().collect::<Vec<_>>()),
        off_board["off_board"]
    );
    assert_eq!(usage.to_string(), off_board["display"]);
}

#[test]
fn standalone_usage_report_matches_python_constructor() {
    #[kernel]
    fn report_source() -> BuildResult<()> {
        let q = qudit(0)?;
        let mut line = drive_line(&q)?;
        drive(&mut line, square(20, 0.1)?)
    }

    let reference = fixture();
    let target = processor_target(&reference["checked_lowering"]["accepted"]["control_system"]);
    let program = compile(&report_source(&target).unwrap(), &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let calculated = program.controller_usage(&[]).unwrap();
    let [processor] = calculated.processors.as_slice() else {
        panic!("expected one processor report");
    };

    let case = &reference["standalone_report"];
    assert_eq!(UsageReport::default().to_string(), case["empty_display"]);
    let report = UsageReport {
        controllers: vec![ControllerProcessors {
            controller: processor.controller,
            model: Some("MeasuredBoard"),
            processors: std::slice::from_ref(processor),
        }],
        off_board: vec!["archive_trace".into(), "send_metrics".into()],
        violations: vec![
            "link 'telemetry' holds 4 requests at once; it has 2 slots: 2 requests over".into(),
        ],
        exceeded: vec![LimitExceeded {
            location: "link 'telemetry'".into(),
            limit: "slots".into(),
            value: 4.0,
            most: 2.0,
            unit: "requests".into(),
        }],
        links: vec![LinkUsage {
            link: 0,
            name: Some("telemetry".into()),
            controller: None,
            calls_per_shot: 6,
            busy_cycles: 0,
            peak_slots_used: 4,
            slots: 2,
            largest_message_bytes: 48,
            slot_bytes: 64,
            bytes_per_shot: 256,
            min_slack_cycles: None,
        }],
    };
    assert_eq!(report.to_string(), case["display"]);
    assert_eq!(json!(report.within_limits()), case["within_limits"]);
    assert_limit_records(&report.exceeded, &case["exceeded"], "supplied report");

    let without_text = UsageReport {
        violations: Vec::new(),
        ..report
    };
    assert_eq!(without_text.to_string(), case["without_text"]["display"]);
    assert_eq!(
        json!(without_text.within_limits()),
        case["without_text"]["within_limits"]
    );
    assert_limit_records(&without_text.exceeded, &case["exceeded"], "without text");
}

#[test]
fn static_function_cost_matches_python_for_rolled_and_unrolled_processors() {
    let reference = fixture();
    let observed_path = OpCounts::default().replace(OpClass::Add, 1).unwrap();
    let observations = [OperationObservations {
        function: "accumulate",
        paths: &[observed_path],
    }];
    for (name, case) in reference["cases"].as_object().unwrap() {
        let input = profile(&case["profile"]);
        let program = scheduled(&case["control_system"]);
        let report = program
            .controller_usage_with_costs(&observations, std::slice::from_ref(&input))
            .unwrap();
        let [processor] = report.processors.as_slice() else {
            panic!("expected one assigned processor for {name}");
        };
        let [function] = processor.functions.as_slice() else {
            panic!("expected one function for {name}");
        };
        let usage = function.static_cost.as_ref().unwrap();
        let wanted = &case["cost"];
        assert_eq!(usage.cost, input);
        assert_eq!(
            usage.cost.total(),
            case["profile"]["total"].as_u64().unwrap() as u128
        );
        assert_eq!(
            usage.cost.runs_on_processor(),
            case["profile"]["runs_on_processor"].as_bool().unwrap()
        );
        assert_eq!(usage.op_count, wanted["op_count"].as_u64().unwrap());
        assert_eq!(usage.unrolled, wanted["unrolled"].as_bool().unwrap());
        assert_eq!(
            usage.state_bytes,
            wanted["state_bytes"].as_u64().unwrap() as u128
        );
        assert_eq!(
            usage.compute_cycles,
            wanted["compute_cycles"].as_u64().unwrap() as u128
        );
        assert_eq!(usage.compute_ns, wanted["compute_ns"].as_f64().unwrap());
        assert_eq!(function.static_slack_ns(), wanted["slack_ns"].as_f64());
        assert_eq!(function.observed.as_ref().unwrap().compute_cycles, 2);

        let prior = program.controller_usage(&observations).unwrap();
        let prior = &prior.processors[0].functions[0];
        assert_eq!(prior.observed, function.observed);
        assert!(prior.static_cost.is_none());
        assert!(prior.static_slack_ns().is_none());
    }
    let dynamic = profile(&reference["dynamic_profile"]);
    assert_eq!(
        dynamic.runs_on_processor(),
        reference["dynamic_profile"]["runs_on_processor"]
            .as_bool()
            .unwrap()
    );
    assert!(!dynamic.violations.is_empty());
}

#[test]
fn standalone_processor_usage_matches_python_with_and_without_clock() {
    let reference = fixture();
    for case in reference["cases"].as_object().unwrap().values() {
        let control = &case["control_system"];
        let settings = &control["controllers"][0]["limits"]["processors"][0];
        let processor = Processor::from_dict(settings).unwrap();
        let mut expected = case["cost"].clone();
        let link = control["links"]
            .as_array()
            .unwrap()
            .iter()
            .find(|link| link["name"] == expected["link"])
            .unwrap();
        // The declaration carries the ID that resolves Python's named link.
        expected["link"] = link["id"].clone();
        let mut function = declaration("accumulate", 240.0);
        function.link = serde_json::from_value(expected["link"].clone()).unwrap();
        assert_standalone_usage(&processor, &function, &case["profile"], &expected);
    }

    let case = &reference["standalone_without_clock"];
    let processor = Processor::from_dict(&case["processor"]).unwrap();
    let mut function = declaration("has_signal", 85.0);
    function.link = 9;
    function.results = vec![ClassicalType::Bits(1)];
    assert_standalone_usage(&processor, &function, &case["profile"], &case["cost"]);
    let mismatched = profile(&reference["cases"]["rolled"]["profile"]);
    assert!(matches!(
        processor.usage(&function, mismatched),
        Err(Error::UnsupportedControllerReport(_))
    ));
}

fn assert_standalone_usage(
    processor: &Processor,
    function: &ClassicalFunction,
    cost: &Value,
    expected: &Value,
) {
    let cost = profile(cost);
    let usage = processor.usage(function, cost.clone()).unwrap();
    assert_eq!(usage.cost, cost);
    assert_eq!(
        json!({
            "function": usage.function,
            "link": usage.link,
            "op_count": usage.op_count,
            "unrolled": usage.unrolled,
            "state_bytes": usage.state_bytes,
            "request_bytes": usage.request_bytes,
            "answer_bytes": usage.answer_bytes,
            "compute_cycles": usage.compute_cycles,
            "compute_ns": usage.compute_ns,
            "max_latency_ns": usage.max_latency_ns,
            "calls_per_shot": usage.calls_per_shot(),
            "slack_ns": usage.slack_ns(),
        }),
        *expected
    );
}

#[test]
fn static_cost_rejects_ambiguous_names_and_inconsistent_loop_counts() {
    let reference = fixture();
    let case = &reference["cases"]["rolled"];
    let input = profile(&case["profile"]);
    let program = scheduled(&case["control_system"]);
    let duplicate = program.controller_usage_with_costs(&[], &[input.clone(), input.clone()]);
    assert!(matches!(
        duplicate,
        Err(Error::UnsupportedControllerReport(_))
    ));
    let mut invalid = input.clone();
    invalid.name = "unknown".to_owned();
    let unknown = program.controller_usage_with_costs(&[], &[invalid]);
    assert!(matches!(
        unknown,
        Err(Error::UnsupportedControllerReport(_))
    ));

    let mut invalid = input;
    invalid.iteration_count = 100;
    assert!(matches!(
        invalid.processor_cycles(&OpCycles::default(), true),
        Err(Error::UnsupportedControllerReport(_))
    ));
}

#[test]
fn static_processor_cycles_keeps_wide_totals_and_rejects_overflow() {
    let reference = fixture();
    let mut input = profile(&reference["cases"]["rolled"]["profile"]);
    input.iteration_count = 0;
    input.ops = OpCounts::default().replace(OpClass::Add, u64::MAX).unwrap();
    let cycles = OpCycles::default()
        .replace(OpClass::Add, u64::MAX)
        .replace(OpClass::Mul, u64::MAX);
    assert_eq!(
        input.processor_cycles(&cycles, true).unwrap(),
        u128::from(u64::MAX).pow(2)
    );
    input.ops = input.ops.replace(OpClass::Mul, u64::MAX).unwrap();
    assert!(matches!(
        input.processor_cycles(&cycles, true),
        Err(Error::UnsupportedControllerReport(_))
    ));
}

#[test]
fn numeric_static_processor_limits_match_python() {
    let reference = fixture();
    for (name, case) in reference["cases"].as_object().unwrap() {
        let program = scheduled(&case["control_system"]);
        let input = profile(&case["profile"]);
        let mut usage = program.controller_usage_with_costs(&[], &[input]).unwrap();
        let processor = &usage.processors[0];
        let limits = &case["static_limits"];
        assert_eq!(
            processor.static_limits.max_ops_per_function,
            limits["max_ops_per_function"].as_u64()
        );
        assert_eq!(
            processor.static_limits.max_ops_total,
            limits["max_ops_total"].as_u64()
        );
        assert_eq!(
            processor.static_limits.max_state_bytes_per_function,
            limits["max_state_bytes_per_function"].as_u64()
        );
        assert_eq!(
            processor.static_limits.max_state_bytes_total,
            limits["max_state_bytes_total"].as_u64()
        );
        let total = processor.static_cost().unwrap().unwrap();
        let wanted = &case["total_cost"];
        assert_eq!(
            total.op_count,
            u128::from(wanted["op_count"].as_u64().unwrap())
        );
        assert_eq!(
            total.state_bytes,
            u128::from(wanted["state_bytes"].as_u64().unwrap())
        );

        let exceeded = usage.processor_static_limits_exceeded().unwrap();
        assert_limit_records(&exceeded, &case["static_exceeded"], name);

        let processor = &mut usage.processors[0];
        let mut second = processor.functions[0].clone();
        processor.functions.push(second.clone());
        assert_eq!(processor.static_cost().unwrap(), Some(total));
        assert_eq!(usage.processor_static_limits_exceeded().unwrap(), exceeded);

        second.function = "without_summary".to_owned();
        second.static_cost = None;
        let processor = &mut usage.processors[0];
        processor.functions.push(second);
        assert!(processor.static_cost().unwrap().is_none());
        let partial = usage.processor_static_limits_exceeded().unwrap();
        let per_function: Vec<_> = exceeded
            .into_iter()
            .filter(|limit| limit.location == "accumulate")
            .collect();
        assert_eq!(partial, per_function);
    }
}

#[test]
fn combined_processor_limits_follow_python_report_order() {
    let reference = fixture();
    for (name, case) in reference["cases"].as_object().unwrap() {
        let program = scheduled(&case["control_system"]);
        let input = profile(&case["profile"]);
        let usage = program.controller_usage_with_costs(&[], &[input]).unwrap();
        let exceeded = usage.limits_exceeded().unwrap();
        assert_limit_records(&exceeded, &case["exceeded"], name);
    }
}

fn assert_limit_records(exceeded: &[LimitExceeded], expected: &Value, name: &str) {
    let expected = expected.as_array().unwrap();
    assert_eq!(exceeded.len(), expected.len(), "{name}");
    for (limit, expected) in exceeded.iter().zip(expected) {
        assert_eq!(limit.location, expected["where"].as_str().unwrap());
        assert_eq!(limit.limit, expected["limit"].as_str().unwrap());
        assert_eq!(limit.value, expected["value"].as_f64().unwrap());
        assert_eq!(limit.most, expected["most"].as_f64().unwrap());
        assert_eq!(limit.unit, expected["unit"].as_str().unwrap());
        assert_eq!(limit.over(), expected["over"].as_f64().unwrap());
    }
}
