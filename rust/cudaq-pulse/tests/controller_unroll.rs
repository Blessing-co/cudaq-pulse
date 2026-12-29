// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::PI;

use cudaq_pulse::export::{ControllerProgram, UnrollError, unroll};
use serde_json::{Value, json};

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_unroll.json"
    ))
    .unwrap()
}

#[test]
fn retained_nested_loops_and_branch_references_match_python() {
    let fixture = fixture();
    let flat = unroll(&fixture["structured"], 36).unwrap();
    assert_eq!(flat, fixture["flat"]);
    assert_eq!(unroll(&flat, 0).unwrap(), flat);
    assert!(matches!(
        unroll(&fixture["structured"], 35),
        Err(UnrollError::EventLimit(35))
    ));
}

#[test]
fn fractional_loop_periods_match_python_cycle_coordinates() {
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_unroll_fractional.json"
    ))
    .unwrap();
    for case in cases {
        let mut program = fixture()["structured"].clone();
        let outer = case["outer_delta"].as_f64().unwrap();
        let inner = case["inner_delta"].as_f64().unwrap();
        let loop_ = &mut program["events"][0];
        if outer != 0.0 {
            let original = loop_["period_cycles"].as_f64().unwrap();
            loop_["period_cycles"] = json!(original + outer);
        }
        if inner != 0.0 {
            let period = &mut loop_["body"][0]["period_cycles"];
            *period = json!(period.as_f64().unwrap() + inner);
        }
        let expected = case["times"].as_array().unwrap();
        let unrolled = unroll(&program, expected.len()).unwrap();
        let times: Vec<_> = unrolled["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|event| json!([event["start_cycles"], event["end_cycles"]]))
            .collect();
        assert_eq!(&times, expected, "{outer} and {inner} cycle offsets");
    }
}

#[test]
fn phases_preserve_signed_zero_and_negative_pi() {
    let mut structured = fixture()["structured"].clone();
    let tone = &mut structured["events"][0]["body"][0]["body"][2]["tones"][0];
    tone["phase_rad"] = json!(-0.0);
    tone["phase_step_rad"] = json!([0.0, -PI]);
    let flat = unroll(&structured, 36).unwrap();
    let events = flat["events"].as_array().unwrap();
    let phases = events
        .iter()
        .filter(|event| event["kind"] == "drive")
        .map(|event| event["phase_rad"].as_f64().unwrap().to_bits())
        .collect::<Vec<_>>();
    let turn = [(-0.0f64).to_bits(), (-PI).to_bits(), (-0.0f64).to_bits()];
    assert_eq!(phases, turn.repeat(2));
}

#[test]
fn frame_updates_without_a_line_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_unroll_symbols.json"
    ))
    .unwrap();
    let mut structured = fixture["structured"].clone();
    let update = structured["events"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap();
    assert_eq!(update["kind"], "frame_update");
    update["line"] = Value::Null;
    let mut expected = fixture["flat"].clone();
    let flat_update = expected["events"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap();
    flat_update["line"] = Value::Null;
    flat_update["qudit"] = json!(-1);
    assert_eq!(unroll(&structured, 4).unwrap(), expected);
}

#[test]
fn rejects_dangling_references_and_broadcast_lines() {
    let fixture = fixture();
    let mut broken = fixture["structured"].clone();
    broken["events"][0]["body"][0]["body"][2]["conditions"][0]["readouts"] = json!([99]);
    assert!(matches!(
        unroll(&broken, 36),
        Err(UnrollError::Invalid(
            "branch references an unavailable readout"
        ))
    ));

    let mut shared = fixture["structured"].clone();
    shared["lines"][0]["broadcast"] = json!(true);
    assert!(matches!(
        unroll(&shared, 36),
        Err(UnrollError::Unsupported("broadcast or coupling lines"))
    ));
}

#[test]
fn whole_cycle_sample_tables_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_unroll_sampled.json"
    ))
    .unwrap();
    let mut structured = fixture["structured"].clone();
    assert_eq!(unroll(&structured, 2).unwrap(), fixture["flat"]);
    structured["sample_rate_ghz"] = json!(3.0);
    assert!(matches!(
        unroll(&structured, 2),
        Err(UnrollError::Invalid(
            "format /1 samples at a whole multiple of the program clock"
        ))
    ));
    structured
        .as_object_mut()
        .unwrap()
        .remove("sample_rate_ghz");
    assert!(matches!(
        unroll(&structured, 2),
        Err(UnrollError::Invalid("missing sample rate"))
    ));
}

#[test]
fn shared_line_handles_and_sync_references_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_unroll_shared.json"
    ))
    .unwrap();
    assert_eq!(unroll(&fixture["structured"], 6).unwrap(), fixture["flat"]);
}

#[test]
fn bounded_classical_calls_and_answer_branches_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_unroll_classical.json"
    ))
    .unwrap();
    let mut structured = fixture["structured"].clone();
    assert_eq!(unroll(&structured, 12).unwrap(), fixture["flat"]);
    structured["events"][0]["body"][4]["conditions"][0]["answers"] = json!([1]);
    assert!(matches!(
        unroll(&structured, 12),
        Err(UnrollError::Invalid(
            "expression or branch references an unavailable classical answer"
        ))
    ));
}

#[test]
fn variable_waits_and_loop_segment_steps_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_unroll_segments.json"
    ))
    .unwrap();
    let mut structured = fixture["structured"].clone();
    assert_eq!(unroll(&structured, 40).unwrap(), fixture["flat"]);
    structured["events"][0]["body"][0]["segment_step"] = json!([999]);
    assert!(matches!(
        unroll(&structured, 40),
        Err(UnrollError::Invalid(
            "event refers to an unknown timing segment"
        ))
    ));
}

#[test]
fn runtime_waveform_operands_and_frame_state_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_unroll_runtime.json"
    ))
    .unwrap();
    for (name, event_limit) in [("waveform", 20), ("frame", 5)] {
        let case = &fixture[name];
        assert_eq!(
            unroll(&case["structured"], event_limit).unwrap(),
            case["flat"],
            "{name}"
        );
    }

    let mut broken = fixture["waveform"]["structured"].clone();
    broken["waveforms"][1]["params"]["amplitude"]["of"][0]["answer"] = json!(1);
    assert!(matches!(
        unroll(&broken, 20),
        Err(UnrollError::Invalid(
            "expression or branch references an unavailable classical answer"
        ))
    ));
}

#[test]
fn tracked_frames_and_wait_segments_use_shared_carrier_handles() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_unroll_shared_metadata.json"
    ))
    .unwrap();
    for (kind, limit) in [("frame", 6), ("segment", 28)] {
        let case = &fixture[kind];
        assert_eq!(
            unroll(&case["structured"], limit).unwrap(),
            case["flat"],
            "{kind}"
        );
    }

    let mut broken = fixture["frame"]["structured"].clone();
    broken["runtime_tones"]["0"]["qudits"][0] = json!(9);
    assert!(matches!(
        unroll(&broken, 6),
        Err(UnrollError::Invalid(
            "event carrier has no handle on its physical line"
        ))
    ));
}

#[test]
fn bound_symbols_and_event_provenance_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_unroll_symbols.json"
    ))
    .unwrap();
    let mut structured = fixture["structured"].clone();
    assert_eq!(unroll(&structured, 4).unwrap(), fixture["flat"]);

    let listed = structured["symbols"].as_array().unwrap();
    let mut mapped = serde_json::Map::new();
    for entry in listed {
        mapped.insert(entry["symbol"].as_str().unwrap().into(), entry.clone());
    }
    let mut map_input = structured.clone();
    map_input["symbols"] = Value::Object(mapped.clone());
    let mut expected = fixture["flat"].clone();
    expected["symbols"] = Value::Object(mapped);
    assert_eq!(unroll(&map_input, 4).unwrap(), expected);

    let mut duplicate = listed.clone();
    duplicate.push(listed[0].clone());
    structured["symbols"] = Value::Array(duplicate.clone());
    assert_eq!(unroll(&structured, 4).unwrap()["symbols"], json!(duplicate));
    assert!(ControllerProgram::from_bytes(&serde_json::to_vec(&structured).unwrap()).is_err());
}

#[test]
fn concrete_unroll_omits_embedded_metadata_like_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_unroll_symbols.json"
    ))
    .unwrap();
    let mut structured = fixture["structured"].clone();
    structured["programs"] = json!({"embedded": fixture["structured"]});
    structured["bindings"] = json!({"embedded": {"amplitude": 0.5}});
    assert_eq!(unroll(&structured, 4).unwrap(), fixture["flat"]);
    assert!(matches!(
        unroll(&structured, 3),
        Err(UnrollError::EventLimit(3))
    ));

    structured["events"][0]["body"][0]["kind"] = json!("invoke");
    assert!(matches!(
        unroll(&structured, 4),
        Err(UnrollError::Decode(_))
    ));
}

#[test]
fn saved_fractional_cycles_and_opaque_metadata_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_unroll_consumer.json"
    ))
    .unwrap();
    let flat = unroll(&fixture["structured"], 4).unwrap();
    assert_eq!(flat, fixture["flat"]);
    assert_eq!(unroll(&flat, 0).unwrap(), flat);
}

#[test]
fn coupling_lines_keep_the_standalone_unroll_refusal() {
    let mut structured = fixture()["structured"].clone();
    structured["lines"][0]["role"] = json!("coupling");
    structured["lines"][0]["qudits"] = json!([0, 1]);
    assert!(matches!(
        unroll(&structured, 36),
        Err(UnrollError::Unsupported("broadcast or coupling lines"))
    ));
}

#[test]
fn offset_loop_coordinates_keep_the_first_placement() {
    let mut structured = fixture()["structured"].clone();
    structured["events"][0]["first_iteration"] = json!(7);
    structured["events"][0]["body"][0]["first_iteration"] = json!(11);
    let flat = unroll(&structured, 36).unwrap();
    let events = flat["events"].as_array().unwrap();
    for (index, iteration, start) in [(0, [7, 11], 0), (6, [7, 12], 160), (18, [8, 11], 480)] {
        assert_eq!(events[index]["iteration"], json!(iteration));
        assert_eq!(events[index]["start_cycles"], start);
    }
}

#[test]
fn loops_without_executions_need_no_period() {
    let mut structured = fixture()["structured"].clone();
    let outer = structured["events"][0].as_object_mut().unwrap();
    outer.remove("period_cycles");
    outer.insert("trips".into(), json!(0));
    assert_eq!(unroll(&structured, 0).unwrap()["events"], json!([]));

    let outer = structured["events"][0].as_object_mut().unwrap();
    outer.insert("trips".into(), json!(i64::MAX));
    outer.insert("period_cycles".into(), Value::Null);
    outer.insert("body".into(), json!([]));
    assert_eq!(unroll(&structured, 0).unwrap()["events"], json!([]));
}
