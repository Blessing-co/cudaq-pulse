// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildError, BuildResult, ClassicalAnswer, ClassicalFunction, ClassicalType,
    CompileOptions, Detail, DetailCondition, DetailEvent, DetailExpression, Event, EventKind,
    EventLayout, LoopMode, Param, PulseKind, Schedule, Target, compile, export::sample_waveform,
    kernel,
};
use serde::Deserialize;
use serde_json::{Value, json};

fn target() -> Target {
    Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap()
}

#[test]
fn scheduled_detail_display_matches_python() {
    use cudaq_pulse::system::QuantumSystem;

    #[kernel]
    fn snapshot() {
        let q = qudit(0)?;
        let mut d = drive_line(&q)?;
        let mut r = readout_line(&q)?;
        drive(&mut d, gaussian(32, 0.1, 8.0)?)?;
        shift_phase(d.tone(), 0.5)?;
        wait(&mut d, 12)?;
        sync(&mut d, &mut r)?;
        let signal = probe(&mut r, square(40, 0.05)?)?;
        let weights = square_complex(8, 1.0, 0.0)?;
        acquire(signal, weights, 4, &[[0.0, 0.0, 0.002], [1.0, 0.0, 0.0]])?;
    }

    #[kernel]
    fn symbolic_snapshot(gain: &ClassicalFunction) -> BuildResult<()> {
        let q = qudit(0)?;
        let mut line = drive_line(&q)?;
        let mut call = submit_classical(gain, &[])?;
        let reply = wait_classical(&mut call, None)?;
        let [ClassicalAnswer::Number(value)] = reply.answers.as_slice() else {
            return Err(BuildError::InvalidInput("expected a real gain"));
        };
        let offset = value.clone() + 0.125;
        shift_phase(line.tone(), offset.clone() * 2.0)?;
        drive(&mut line, square(40, offset.clone() * 0.25)?)?;
        drive(
            &mut line,
            square(40, offset.clone() * offset.clone() + 0.25)?,
        )?;
        let nested = wf_add(gaussian(40, offset * 0.125, 8.0)?, square(40, 0.05)?)?;
        drive(&mut line, nested)
    }

    let expected: Value =
        serde_json::from_str(include_str!("../../../tests/parity/detail_display.json")).unwrap();
    let target = QuantumSystem::from_dict(&expected["system"])
        .unwrap()
        .target()
        .unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let mut gain = ClassicalFunction::new("gain", 20.0);
    gain.results = vec![ClassicalType::F64];
    for (program, expected) in [
        (snapshot(&target).unwrap(), &expected),
        (
            symbolic_snapshot(&target, &gain).unwrap(),
            &expected["symbolic"],
        ),
    ] {
        let detail = compile(&program, &options)
            .unwrap()
            .lower(&[])
            .unwrap()
            .detail()
            .unwrap();
        check_display(&detail, expected);
    }

    let fine_delay = &expected["fine_delay"];
    let mut source = expected["system"].clone();
    source["control_system"] = fine_delay["control_system"].clone();
    let target = QuantumSystem::from_dict(&source).unwrap().target().unwrap();
    let delayed = compile(&snapshot(&target).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let expected_detail = fine_delay["detail"].as_str().unwrap();
    assert_eq!(delayed.detail().unwrap().to_string(), expected_detail);
    assert_eq!(
        delayed.detail_for_controller(0).unwrap().to_string(),
        expected_detail
    );
}

fn check_display(detail: &Detail, expected: &Value) {
    let events: Vec<_> = detail
        .events()
        .map(|event| detail.display_event(event).to_string())
        .collect();
    let acquisitions: Vec<_> = detail
        .acquisitions
        .iter()
        .map(|window| detail.display_acquisition(window).to_string())
        .collect();
    assert_eq!(json!(events), expected["events"]);
    assert_eq!(json!(acquisitions), expected["acquisitions"]);
    assert_eq!(detail.to_string(), expected["detail"]);
}

#[test]
fn broadcast_schedule_lines_and_detail_display_match_python() {
    use cudaq_pulse::system::QuantumSystem;

    #[kernel]
    fn broadcast_snapshot() -> BuildResult<()> {
        let mut spot = drive_line_named(&qudit(0)?, "spot")?;
        let mut beam = broadcast_drive_line_named("beam")?;
        drive(&mut spot, square(12, 0.1)?)?;
        sync(&mut spot, &mut beam)?;
        drive(&mut beam, square(20, 0.05)?)
    }

    let golden: Value =
        serde_json::from_str(include_str!("../../../tests/parity/detail_display.json")).unwrap();
    let expected = &golden["broadcast"];
    let target = QuantumSystem::from_dict(&expected["system"])
        .unwrap()
        .target()
        .unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let program = compile(&broadcast_snapshot(&target).unwrap(), &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let schedule_lines = program
        .lines()
        .unwrap()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>();
    assert_eq!(json!(schedule_lines), expected["schedule_lines"]);
    for detail in [
        program.detail().unwrap(),
        program.detail_for_controller(0).unwrap(),
    ] {
        assert_eq!(detail.broadcast_members(0), None);
        assert_eq!(detail.broadcast_members(1), Some([0, 1].as_slice()));
        check_display(&detail, expected);
    }
}

#[test]
fn a_quadrillion_rolled_waits_are_indexed_without_expansion() {
    #[kernel]
    fn waits() {
        let q = qudit(0)?;
        let mut line = drive_line(&q)?;
        repeat(0..1_000_000_000_000_000_i64, LoopMode::Recorded, {
            wait(&mut line, 4)?;
        })?;
    }

    let target = target();
    let program = compile(&waits(&target).unwrap(), &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let schedule = program.schedule().unwrap();
    assert_eq!(schedule.len(), 1_000_000_000_000_000);
    assert!(!schedule.is_empty());
    for (index, start) in [(0, 0), (7, 28), (schedule.len() - 1, 3_999_999_999_999_996)] {
        let event = schedule.get(index).unwrap();
        assert_eq!(event.operation(), Some("wait"));
        assert_eq!(event.line(), Some(0));
        assert_eq!(event.qudit(), Some(0));
        assert_eq!(event.start(), Some(start));
        assert_eq!(event.duration_cycles(), Some(4));
    }
    assert!(schedule.get(schedule.len()).is_none());
    assert_eq!(
        schedule.iter().next_back(),
        schedule.get(schedule.len() - 1)
    );
}

#[test]
fn a_compiled_schedule_uses_the_float_waits_shortest_duration() {
    #[kernel]
    fn waited() {
        let gap = Param::<f64>::new(0, "gap");
        let q = qudit(0)?;
        let mut drive_line = drive_line(&q)?;
        variable_wait(&mut drive_line, gap.expr(), 4, Some(8))?;
        drive(&mut drive_line, square(16, 0.2)?)?;
    }

    let target = target();
    let compiled = compile(&waited(&target).unwrap(), &CompileOptions::default()).unwrap();
    let schedule = compiled.schedule().unwrap();
    assert_eq!(schedule.len(), 2);
    assert_eq!(schedule.get(0).unwrap().duration_cycles(), Some(4));
    assert_eq!(schedule.get(1).unwrap().start(), Some(4));

    let call = compiled.lower(&[Argument::Float(6.0)]).unwrap();
    assert!(call.rescheduled());
    assert_eq!(call.schedule().unwrap().get(1).unwrap().start(), Some(6));
    assert_eq!(
        compiled.schedule().unwrap().get(1).unwrap().start(),
        Some(4)
    );
}

#[test]
fn a_float_waveform_duration_marks_the_call_and_its_cached_schedule() {
    #[kernel]
    fn pulse() {
        let width = Param::<f64>::new(0, "width");
        let q = qudit(0)?;
        let mut line = drive_line(&q)?;
        let cycles = (width.expr() + 0.5).cast(cudaq_pulse::NumericType::I64);
        drive(&mut line, square(cycles, 0.2)?)?;
    }

    let target = target();
    let compiled = compile(&pulse(&target).unwrap(), &CompileOptions::default()).unwrap();
    for width in [14.0, 16.0, 16.0] {
        let call = compiled.lower(&[Argument::Float(width)]).unwrap();
        assert!(call.rescheduled());
        assert_eq!(call.duration_cycles().unwrap(), width as i64);
    }
    assert_eq!(compiled.cache_info().hits, 1);
}

#[test]
fn wait_and_tone_change_match_the_python_detail_example() {
    #[kernel]
    fn timeline() {
        let q = qudit(0)?;
        let mut d = drive_line(&q)?;
        let mut r = readout_line(&q)?;
        drive(&mut d, square(80, 0.3)?)?;
        shift_phase(d.tone(), 0.5)?;
        wait(&mut d, 40)?;
        sync(&mut d, &mut r)?;
        readout(&mut r, square(800, 0.05)?)?;
    }

    let detail = compile(&timeline(&target()).unwrap(), &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
        .detail()
        .unwrap();
    assert_eq!(detail.clock_ghz, 2.0);
    assert_eq!(detail.lines.len(), 2);
    assert!(detail.acquisitions.is_empty());
    let events = detail.events().collect::<Vec<_>>();
    let [
        DetailEvent::Pulse(drive),
        DetailEvent::ToneChange(change),
        DetailEvent::Wait(wait),
        DetailEvent::Pulse(readout),
    ] = events.as_slice()
    else {
        panic!("unexpected controller events: {events:?}");
    };

    assert_eq!(
        (drive.index, drive.kind, drive.line),
        (0, PulseKind::Drive, Some(0))
    );
    assert_eq!(
        (drive.start_cycles, drive.duration_cycles),
        (Some(0), Some(80))
    );
    assert_eq!(
        (change.index, change.line, change.start_cycles),
        (1, Some(0), Some(80))
    );
    assert_eq!(change.change, "shift_phase");
    assert_eq!(change.phase_rad, Some(0.5));
    assert_eq!(
        change.value.and_then(|value| detail.expression(value)),
        Some(&DetailExpression::Number(0.5))
    );
    assert_eq!((wait.index, wait.line), (2, Some(0)));
    assert_eq!(
        (wait.start_cycles, wait.duration_cycles),
        (Some(80), Some(40))
    );
    assert_eq!(
        (readout.index, readout.kind, readout.line),
        (4, PulseKind::Readout, Some(1))
    );
    assert_eq!(
        (readout.start_cycles, readout.duration_cycles),
        (Some(120), Some(800))
    );
    assert_eq!(
        detail.pulses.as_slice(),
        &[(*drive).clone(), (*readout).clone()]
    );
}

#[test]
fn waits_and_pulses_keep_both_python_branch_arms() {
    #[kernel]
    fn conditional() {
        let q = qudit(0)?;
        let mut d = drive_line(&q)?;
        let mut r = readout_line(&q)?;
        let measured = readout(&mut r, square(32, 0.05)?)?;
        sync(&mut d, &mut r)?;
        if measured {
            wait(&mut d, 8)?;
            drive(&mut d, square(16, 0.2)?)?;
        } else {
            drive(&mut d, square(24, 0.1)?)?;
        }
    }

    let detail: Detail = compile(&conditional(&target()).unwrap(), &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
        .detail()
        .unwrap();
    let events = detail.events().collect::<Vec<_>>();
    let [
        DetailEvent::Pulse(readout),
        DetailEvent::Wait(wait),
        DetailEvent::Pulse(positive),
        DetailEvent::Pulse(negative),
    ] = events.as_slice()
    else {
        panic!("unexpected controller events: {events:?}");
    };

    let condition = DetailCondition {
        branch: 0,
        arm: true,
        test: "is_set".into(),
        readouts: vec![0],
        answers: vec![],
        result: None,
        expression: None,
        measurements: None,
    };
    assert!(readout.conditions.is_empty());
    assert_eq!(wait.conditions, std::slice::from_ref(&condition));
    assert_eq!(positive.conditions, std::slice::from_ref(&condition));
    assert_eq!(
        negative.conditions,
        [DetailCondition {
            arm: false,
            ..condition
        }]
    );
    assert_eq!((readout.index, readout.start_cycles), (0, Some(0)));
    assert_eq!((wait.index, wait.start_cycles), (2, Some(32)));
    assert_eq!((positive.index, positive.start_cycles), (3, Some(40)));
    assert_eq!((negative.index, negative.start_cycles), (4, Some(32)));
}

#[test]
fn runtime_carrier_detail_includes_native_lines_and_probe_acquisitions() {
    #[kernel]
    fn probed() {
        let q = runtime_qudit(0)?;
        let mut d = drive_line(&q)?;
        let mut r = readout_line(&q)?;
        drive(&mut d, square(16, 0.1)?)?;
        sync(&mut d, &mut r)?;
        let measured = probe(&mut r, square(32, 0.05)?)?;
        let weights = square_complex(16, 1.0, 0.0)?;
        acquire(measured, weights, 4, &[[0.0, 0.0, 0.002], [1.0, 0.0, 0.0]])?;
    }

    let target = target();
    let compiled = compile(&probed(&target).unwrap(), &CompileOptions::default()).unwrap();
    for carrier in [1, 2] {
        let schedule = compiled.lower_placed(&[], &[carrier]).unwrap();
        let detail = schedule.detail().unwrap();
        let lines = detail
            .controller_lines()
            .map(|(index, line, frequency)| (index, line.role.as_str(), line.qudit, frequency))
            .collect::<Vec<_>>();
        assert_eq!(
            lines,
            [
                (
                    0,
                    "drive",
                    Some(carrier),
                    Some(target.qudit_frequencies_hz()[carrier as usize])
                ),
                (
                    1,
                    "readout",
                    Some(carrier),
                    Some(target.readout_frequencies_hz()[carrier as usize])
                ),
            ]
        );
        assert_eq!(detail.clock_ghz, target.clock_ghz());
        let [window] = detail.acquisitions.as_slice() else {
            panic!("unexpected acquisitions: {:?}", detail.acquisitions);
        };
        assert_eq!(window.index, 0);
        assert_eq!(window.offset_cycles, Some(4));
        assert_eq!(window.window_start_cycles, Some(20));
        assert_eq!(window.window_cycles, Some(16));
        assert_eq!(window.levels, [[0.0, 0.0, 0.002], [1.0, 0.0, 0.0]]);
        assert_eq!(detail.pulses[window.probe].kind, PulseKind::Probe);
        assert_eq!(detail.pulses[window.probe].line, Some(1));
        assert!(detail.waveform(window.weights).is_some());
    }
}

#[test]
fn measured_tone_changes_keep_their_python_conditions_and_frequencies() {
    #[kernel]
    fn retuned() {
        let q = qudit(0)?;
        let mut d = drive_line(&q)?;
        let mut r = readout_line(&q)?;
        let bit = readout(&mut r, square(32, 0.05)?)?;
        sync(&mut r, &mut d)?;
        if bit {
            drive(&mut d, square(16, 0.1)?)?;
            set_frequency(d.tone(), 5.01e9)?;
        } else {
            drive(&mut d, square(16, 0.1)?)?;
            set_frequency(d.tone(), 5.02e9)?;
        }
    }

    let detail = compile(
        &retuned(&target()).unwrap(),
        &CompileOptions {
            passes: &[],
            ..CompileOptions::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap()
    .detail()
    .unwrap();
    let changes = detail
        .events()
        .filter_map(|event| match event {
            DetailEvent::ToneChange(change) => Some(change),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(changes.len(), 2);
    for (change, arm, frequency) in [(changes[0], true, 5.01e9), (changes[1], false, 5.02e9)] {
        assert_eq!(change.change, "set_frequency");
        assert_eq!(change.frequency_hz, Some(frequency));
        let [condition] = change.conditions.as_slice() else {
            panic!("unexpected conditions: {:?}", change.conditions);
        };
        assert_eq!((condition.branch, condition.arm), (0, arm));
        assert_eq!(condition.test, "is_set");
        assert_eq!(condition.readouts, [0]);
    }
}

#[derive(Deserialize)]
struct PulseReference {
    qudit: i64,
    iteration: Vec<i64>,
    frequency_hz: Option<f64>,
    phase_rad: Option<f64>,
    sample_count: usize,
    first_sample: [f64; 2],
    last_sample: [f64; 2],
}

#[derive(Deserialize)]
struct ViewsReference {
    schedule: Vec<Value>,
    pulses: Vec<PulseReference>,
    synthetic: Vec<Value>,
}

fn event_fields(event: &Event) -> Value {
    json!({
        "kind": event.operation(),
        "line": event.line(),
        "qudit": event.qudit().unwrap_or(-1),
        "start_cycles": event.start_cycles,
        "duration_cycles": event.duration_cycles(),
        "start": event.start(),
        "end": event.end(),
        "link": event.link(),
    })
}

fn check_optional_float(actual: Option<f64>, expected: Option<f64>, tolerance: f64) {
    match (actual, expected) {
        (Some(actual), Some(expected)) => assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}, tolerance {tolerance}"
        ),
        _ => assert_eq!(actual, expected),
    }
}

#[test]
fn schedule_and_pulse_views_match_python() {
    #[kernel]
    fn timeline() {
        let q = qudit(0)?;
        let mut d = drive_line(&q)?;
        let mut r = readout_line(&q)?;
        repeat(0..12, LoopMode::Recorded, {
            drive(&mut d, square(8, 0.3)?)?;
            shift_phase(d.tone(), 0.125)?;
        })?;
        sync(&mut d, &mut r)?;
        readout(&mut r, square(16, 0.05)?)?;
    }

    let expected: ViewsReference = serde_json::from_str(include_str!(
        "../../../tests/parity/scheduled_event_views.json"
    ))
    .unwrap();
    let program = compile(
        &timeline(&target()).unwrap(),
        &CompileOptions {
            schedule: Schedule::Asap,
            ..CompileOptions::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let schedule = program.events(100).unwrap();
    assert_eq!(schedule.layout, EventLayout::Flat);
    assert_eq!(
        schedule
            .root_events()
            .iter()
            .map(event_fields)
            .collect::<Vec<_>>(),
        expected.schedule
    );
    let detail = program.detail().unwrap();
    assert_eq!(detail.pulses.len(), expected.pulses.len());
    for (pulse, reference) in detail.pulses.iter().zip(expected.pulses) {
        assert_eq!(pulse.qudit, Some(reference.qudit));
        assert_eq!(pulse.iteration, reference.iteration);
        check_optional_float(pulse.frequency_hz, reference.frequency_hz, 1e-5);
        check_optional_float(pulse.phase_rad, reference.phase_rad, 1e-12);
        let waveform = pulse.waveform(&detail).unwrap();
        let samples = sample_waveform(waveform, pulse.duration_cycles.unwrap(), 1, 1).unwrap();
        assert_eq!(samples.re.len(), reference.sample_count);
        assert_eq!(samples.im.len(), reference.sample_count);
        let last = reference.sample_count - 1;
        assert_eq!([samples.re[0], samples.im[0]], reference.first_sample);
        assert_eq!([samples.re[last], samples.im[last]], reference.last_sample);
    }
    let events = [
        ("submit", 3, None, Some(20), Some(4)),
        ("answer", 3, None, Some(24), Some(0)),
        ("wait", 5, Some(2), None, None),
    ];
    for ((kind, line, qudit, start_cycles, duration_cycles), fields) in
        events.into_iter().zip(&expected.synthetic)
    {
        let event = Event {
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
        assert_eq!(event_fields(&event), *fields);
    }
}

#[test]
fn recorded_waits_and_pulses_keep_their_python_iteration_coordinates() {
    #[kernel]
    fn repeated() {
        let q = qudit(0)?;
        let mut d = drive_line(&q)?;
        repeat(0..3, LoopMode::Recorded, {
            drive(&mut d, square(20, 0.2)?)?;
            shift_phase(d.tone(), -0.25)?;
            wait(&mut d, 4)?;
        })?;
    }

    let detail = compile(&repeated(&target()).unwrap(), &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap()
        .detail()
        .unwrap();
    let mut events = detail.events();
    for iteration in 0..3 {
        let Some(DetailEvent::Pulse(pulse)) = events.next() else {
            panic!("round {iteration} is missing its pulse");
        };
        let Some(DetailEvent::Wait(wait)) = events.next() else {
            panic!("round {iteration} is missing its wait");
        };
        assert_eq!(pulse.iteration, [iteration]);
        assert_eq!(wait.iteration, [iteration]);
        assert_eq!(pulse.start_cycles, Some(24 * iteration));
        assert_eq!(wait.start_cycles, Some(24 * iteration + 20));
        assert_eq!(pulse.phase_rad, Some(-0.25 * iteration as f64));
    }
    let Some(DetailEvent::ToneChange(change)) = events.next() else {
        panic!("the retained loop is missing its final tone change");
    };
    assert!(change.iteration.is_empty());
    assert_eq!(change.start_cycles, Some(68));
    assert_eq!(change.phase_rad, Some(-0.75));
    assert!(events.next().is_none());
}
