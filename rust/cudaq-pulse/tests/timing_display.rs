// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::{Event, EventKind, LoopTiming, ReservedAnswer, Segment, Timing, TimingBreak};

#[test]
fn timing_records_display_matches_python() {
    let unstated = LoopTiming {
        trips: Some(100),
        period_cycles: None,
        first_start_cycles: Some(8),
        repeated_period_cycles: Some(64),
        held_cycles: 45,
        parent: Some(0),
        source_file: None,
        source_line: None,
    };
    let stated = LoopTiming {
        period_cycles: Some(78),
        repeated_period_cycles: Some(78),
        source_file: Some("remote's/écho.py".into()),
        source_line: Some(19),
        ..unstated.clone()
    };
    let unbound = LoopTiming {
        trips: None,
        held_cycles: 0,
        ..unstated.clone()
    };
    let reservation = ReservedAnswer {
        function: "phase".into(),
        calls: 3,
        cycles: 400,
    };
    let quoted = ReservedAnswer {
        function: "classical'\"\t\r\n\\\x08\u{00a0}\u{200b}\u{200d}\u{0301}\u{20dd}\u{e0001}"
            .into(),
        calls: 1,
        cycles: 3,
    };
    let initial = Segment {
        index: 0,
        opened_by: "start".into(),
        line_or_link: None,
        start_cycles: 0,
        min_shift_cycles: 0,
        max_shift_cycles: Some(0),
        previous: None,
    };
    let bounded = Segment {
        index: 1,
        opened_by: "wait".into(),
        line_or_link: Some(0),
        start_cycles: 1264,
        min_shift_cycles: 0,
        max_shift_cycles: Some(160),
        previous: Some(0),
    };
    let unbounded = Segment {
        index: 2,
        opened_by: "answer".into(),
        line_or_link: Some(1),
        start_cycles: 1292,
        min_shift_cycles: 0,
        max_shift_cycles: None,
        previous: Some(1),
    };
    let point = TimingBreak {
        cause: "wait".into(),
        site: None,
        line_or_link: Some(0),
        function: "phase".into(),
        min_duration_cycles: 0,
        max_duration_cycles: Some(80),
        trips: 1,
        first_start_cycles: Some(10),
        held_lines: vec![0],
        free_lines: vec![],
        moved_lines: vec![0],
    };
    let fixed = Timing {
        lines: vec![],
        breaks: vec![],
        loops: vec![],
        reserved: vec![],
    };
    let single_break = Timing {
        breaks: vec![point.clone()],
        ..fixed.clone()
    };
    let several_breaks = Timing {
        breaks: vec![point.clone(), point.clone()],
        ..fixed.clone()
    };
    let answer = TimingBreak {
        cause: "answer".into(),
        line_or_link: Some(4),
        function: "dec'ode".into(),
        max_duration_cycles: None,
        trips: 2,
        first_start_cycles: None,
        held_lines: vec![1, 2],
        free_lines: vec![3],
        ..point.clone()
    };
    let event = |kind: &str, line, qudit, start_cycles, duration_cycles| Event {
        kind: EventKind::Timed {
            kind: kind.into(),
            line,
            qudit,
            duration_cycles,
        },
        start_cycles,
        shifts: vec![],
        subtree_end: 1,
    };
    let actual = BTreeMap::from([
        ("stated loop", stated.to_string()),
        ("unspecified period", unstated.to_string()),
        ("unbound loop", unbound.to_string()),
        ("reserved answer", reservation.to_string()),
        (
            "reserved answer with escaped characters",
            quoted.to_string(),
        ),
        ("initial segment", initial.to_string()),
        ("bounded segment", bounded.to_string()),
        ("unbounded segment", unbounded.to_string()),
        ("fixed timing summary", fixed.to_string()),
        ("bounded wait timing break", point.to_string()),
        ("unbounded answer timing break", answer.to_string()),
        ("one elastic timing break", single_break.to_string()),
        ("multiple elastic timing breaks", several_breaks.to_string()),
        (
            "scheduled drive",
            event("drive", 2, Some(1), Some(16), Some(40)).to_string(),
        ),
        (
            "scheduled answer",
            event("answer", 3, None, Some(56), Some(0)).to_string(),
        ),
        (
            "unscheduled wait",
            event("wait", 5, Some(2), None, None).to_string(),
        ),
    ]);
    let expected: BTreeMap<&str, String> =
        serde_json::from_str(include_str!("../../../tests/parity/timing_display.json")).unwrap();
    assert_eq!(
        actual.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>()
    );
    for (case, observed) in actual {
        assert_eq!(observed, expected[case], "{case}");
    }
}

#[test]
fn timing_fields_match_python_on_the_same_schedule() {
    use cudaq_pulse::{Module, ReadOptions};
    use serde_json::{Value, json};

    let fixtures: BTreeMap<String, Value> =
        serde_json::from_str(include_str!("../../../tests/parity/timing_fields.json")).unwrap();
    for (name, case) in fixtures {
        let module = Module::read(
            case["mlir"].as_str().unwrap().as_bytes(),
            &ReadOptions::default(),
        )
        .unwrap();
        let timing = module.timing().unwrap();
        let lines: Vec<_> = timing
            .lines
            .iter()
            .map(|line| json!([line.role, line.qudit.unwrap_or(-1)]))
            .collect();
        let ends: Vec<_> = timing
            .lines
            .iter()
            .map(|line| line.end_cycles.unwrap_or(-1))
            .collect();
        let moved: Vec<_> = timing
            .breaks
            .iter()
            .map(|point| &point.moved_lines)
            .collect();
        let breaks: Vec<_> = timing
            .breaks
            .iter()
            .map(|point| {
                json!({
                    "cause": point.cause,
                    "function": point.function,
                    "wait_line": point.wait_line(),
                    "bounds_cycles": point.bounds_cycles(),
                    "shift_cycles": point.shift_cycles(),
                    "held_lines": point.held_lines,
                    "free_lines": point.free_lines,
                    "trips": point.trips,
                    "first_cycles": point.first_start_cycles,
                })
            })
            .collect();
        let loops: Vec<_> = timing
            .loops
            .iter()
            .map(|row| {
                json!({
                    "trips": row.trips.unwrap_or(-1),
                    "period_cycles": row.period_cycles,
                    "held_cycles": row.held_cycles,
                })
            })
            .collect();
        let reserved: Vec<_> = timing
            .reserved
            .iter()
            .map(|row| json!({"function": row.function, "calls": row.calls, "cycles": row.cycles}))
            .collect();
        assert_eq!(
            json!({
                "exact": timing.exact(), "lines": lines, "ends": ends,
                "moves": moved, "breaks": breaks, "loops": loops, "reserved": reserved,
            }),
            case["timing"],
            "{name}"
        );
    }
}

#[test]
fn timing_uses_the_full_program_duration_as_a_floor() -> Result<(), Box<dyn std::error::Error>> {
    use cudaq_pulse::system::QuantumSystem;
    use cudaq_pulse::{
        BuildResult, ClassicalArgument, ClassicalFunction, ClassicalType, CompileOptions, compile,
        kernel,
    };
    use serde_json::{Value, json};

    #[kernel]
    fn trailing_answer(answer: &ClassicalFunction) -> BuildResult<()> {
        let carrier = qudit(0)?;
        let mut line = readout_line(&carrier)?;
        let outcome = readout(&mut line, square(40, 0.05)?)?;
        let mut pending = submit_classical(answer, &[ClassicalArgument::Measurements(&[outcome])])?;
        wait_classical(&mut pending, None)?;
        Ok(())
    }

    let mut system: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/surface17-inline.json"
    ))?;
    system["layout"] = json!([0, 1]);
    system["control_system"] = json!({"links": {"fb": {"fixed_ns": 4, "feedback_ns": 8}}});
    let system = QuantumSystem::from_dict(&system)?;
    let target = system.target()?;
    let mut answer = ClassicalFunction::new("next_wait__1", 200.0);
    answer.link = system
        .control_configuration()
        .and_then(|control| control.link_index("fb"))
        .expect("the feedback link is configured");
    answer.args = vec![ClassicalType::Bits(1)];
    answer.results = vec![ClassicalType::F64];
    let program = compile(
        &trailing_answer(&target, &answer)?,
        &CompileOptions::default(),
    )?
    .lower(&[])?;
    let fixtures: Value =
        serde_json::from_str(include_str!("../../../tests/parity/timing_fields.json"))?;
    let case = &fixtures["trailing answer"];
    let timing = program.timing()?;
    assert!(timing.exact());
    let reserved: Vec<_> = timing
        .reserved
        .iter()
        .map(|row| json!({"function": row.function, "calls": row.calls, "cycles": row.cycles}))
        .collect();
    assert_eq!(json!(reserved), case["timing"]["reserved"]);
    let line_end = timing.scheduled_line_end_cycles();
    let latest = timing.latest_end_cycles(&program)?;
    assert_eq!(json!([line_end]), case["timing"]["ends"]);
    assert_eq!(json!(latest), case["latest_end_cycles"]);
    assert_eq!(latest, program.latest_end_cycles()?);
    assert!(program.duration_cycles()? > line_end);
    Ok(())
}
