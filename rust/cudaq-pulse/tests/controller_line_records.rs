// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::{
    Target,
    controller::{
        DriveLine, DriveLineOptions, LineOptions, MoveLine, ReadoutLine, ReadoutReturnDelay,
        ReadoutSource,
    },
    system::QuantumSystem,
};
use serde_json::{Value, json};

#[test]
fn missing_named_line_diagnostics_match_python() {
    use cudaq_pulse::{BuildError, BuildResult, ErrorCode, kernel};

    #[kernel]
    fn missing_drive(carrier: i64, name: &str) -> BuildResult<()> {
        let q = qudit(carrier)?;
        let mut line = drive_line_named(&q, name)?;
        drive(&mut line, square(40, 0.05)?)
    }

    #[kernel]
    fn missing_readout(carrier: i64, name: &str) -> BuildResult<()> {
        let q = qudit(carrier)?;
        let mut line = readout_line_named(&q, name)?;
        readout(&mut line, square(40, 0.05)?)?;
        Ok(())
    }

    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_line_records.json"
    ))
    .unwrap();
    let mut document: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/oscillator.system.json"
    ))
    .unwrap();
    for case in fixture["missing_names"].as_array().unwrap() {
        document["control_system"] = case["control"].clone();
        let system = QuantumSystem::from_dict(&document).unwrap();
        let target = system.target().unwrap();
        let carrier = case["carrier"].as_i64().unwrap();
        let name = case["name"].as_str().unwrap();
        let role = case["role"].as_str().unwrap();
        let error = match role {
            "drive" => missing_drive(&target, carrier, name),
            "readout" => missing_readout(&target, carrier, name),
            role => panic!("unknown line role {role}"),
        }
        .err()
        .expect("the named line is absent");
        assert_eq!(case["kind"], "CompilationError");
        assert_eq!(case["code"], "control_system");
        assert!(matches!(error, BuildError::UnknownNamedLine(_)));
        assert_eq!(
            error.error_code().map(ErrorCode::as_str),
            case["code"].as_str()
        );
        assert_eq!(error.to_string(), case["message"]);
        if name == "absent" {
            let binding = &fixture["unnamed_binding"][role];
            assert_eq!(binding["kind"], "LineKeywordError");
            assert_eq!(
                error.error_code().map(ErrorCode::as_str),
                binding["code"].as_str()
            );
        }
    }
}

#[test]
fn move_lines_expose_the_controller_rule_and_trajectory() {
    let rule = |positions: &[Vec<f64>], at: &BTreeMap<i64, i64>, moving: &BTreeMap<i64, i64>| {
        let source = &positions[at[&0] as usize];
        let end = &positions[moving[&0] as usize];
        Ok(1_000.0 * (source[0] - end[0]).hypot(source[1] - end[1]))
    };
    let line = MoveLine::new(Some("tweezers"), rule).unwrap();
    assert_eq!(line.name(), Some("tweezers"));
    assert_eq!(line.to_string(), "MoveLine(name='tweezers')");
    assert_eq!(MoveLine::new(None, rule).unwrap().to_string(), "MoveLine()");
    assert!(MoveLine::new(Some(""), rule).is_err());
    assert_eq!(
        line.path(&[0.0, 0.0], &[6.0, 8.0], 0.5).unwrap(),
        [3.0, 4.0]
    );
    assert!(line.path(&[0.0], &[1.0, 1.0], 0.5).is_err());
    assert_eq!(
        line.shortest_ns(
            &[vec![0.0, 0.0], vec![6.0, 8.0]],
            &BTreeMap::from([(0, 0)]),
            &BTreeMap::from([(0, 1)])
        )
        .unwrap(),
        10_000.0
    );

    let mut data: Value = serde_json::from_str(include_str!(
        "../../../examples/rust/targets/neutral_atom_control_electronics.json"
    ))
    .unwrap();
    let exported = Target::from_json(data.to_string()).unwrap();
    let outputs = exported.controller_move_lines(0).collect::<Vec<_>>();
    let [output] = outputs.as_slice() else {
        panic!("expected the Python example's move output");
    };
    let published = &data["move_lines"][0];
    assert_eq!(Some(output.index), published["index"].as_i64());
    assert_eq!(output.name, published["name"].as_str());
    assert!(output.rule.is_none());
    assert!(exported.controller_move_lines(1).next().is_none());

    data["move_lines"][0]["name"] = json!("tweezers");
    let mut target = Target::from_json(data.to_string()).unwrap();
    assert!(target.move_line_rule(Some("tweezers")).unwrap().is_none());
    assert!(target.move_line_rule(Some("missing")).is_err());
    target
        .set_move_line(line.with_path(|start, end, t| {
            start
                .iter()
                .zip(end)
                .map(|(&a, &b)| a + (b - a) * t * t)
                .collect()
        }))
        .unwrap();
    let attached = target.move_line_rule(Some("tweezers")).unwrap().unwrap();
    assert_eq!(
        attached.path(&[0.0, 0.0], &[6.0, 8.0], 0.5).unwrap(),
        [1.5, 2.0]
    );
    assert!(target.move_line_rule(None).unwrap().is_some());
    let output = target.controller_move_lines(0).next().unwrap();
    assert_eq!(output.name, Some("tweezers"));
    assert!(std::ptr::eq(output.rule.unwrap(), attached));
}

#[test]
fn controller_authored_move_lines_match_python_through_compilation() {
    use cudaq_pulse::{
        BuildError, CompileOptions, Schedule, SiteKind, compile, kernel, system::QuditHandle,
    };

    #[kernel]
    fn round_trip(atom: QuditHandle<'_>) {
        let atom = bound_qudit(atom)?;
        let mut line = get_move_line(Some("tweezers"))?;
        move_to(&mut line, &[atom], &[4], None)?;
        move_to(&mut line, &[atom], &[0], None)?;
    }

    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_line_records.json"
    ))
    .unwrap();
    let expected = &fixture["authored_move_lines"];
    let mut source: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/neutral-atom.json"
    ))
    .unwrap();
    source["sites"]
        .as_array_mut()
        .unwrap()
        .push(expected["extra_site"].clone());
    source["control_system"] = json!({"controllers": expected["controllers"]});
    let base = QuantumSystem::from_dict(&source).unwrap();
    let line =
        |name| MoveLine::new(name, |_, at, _| Ok(if at[&0] == 0 { 13.25 } else { 1.5 })).unwrap();
    let configured = base
        .with_controller_move_lines(1, [line(None), line(Some("tweezers"))])
        .unwrap()
        .with_controller_move_lines(0, [line(Some("park"))])
        .unwrap();
    let control = configured.control_configuration().unwrap();
    let names: Vec<Vec<_>> = control
        .controllers()
        .map(|controller| controller.move_lines().iter().map(MoveLine::name).collect())
        .collect();
    assert_eq!(names, [vec![Some("park")], vec![None, Some("tweezers")]]);
    assert!(
        base.control_configuration()
            .unwrap()
            .controller(1)
            .unwrap()
            .move_lines()
            .is_empty()
    );
    assert_eq!(configured.as_dict(), base.as_dict());

    let target = configured.target().unwrap();
    let wire = target.canonical_json();
    let document: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(document["move_lines"], expected["target_rows"]);
    let restored = Target::from_json(wire).unwrap();
    assert!(restored.move_line_rule(Some("tweezers")).unwrap().is_none());
    assert!(target.move_line_rule(Some("tweezers")).unwrap().is_some());

    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let kernel = round_trip(&target, configured.qudit_handle(0).unwrap()).unwrap();
    let program = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
    let tree = program.backend_tree().unwrap().sites;
    let moves: Vec<_> = tree
        .sites
        .iter()
        .filter(|site| matches!(site.kind, SiteKind::Move { .. }))
        .map(|site| {
            assert_eq!(tree.lines[site.line.unwrap()].carrier, Some(2));
            (site.start_cycles, site.duration_cycles)
        })
        .collect();
    assert_eq!(json!(moves), expected["moves"]);

    let other_rules = configured
        .with_controller_move_lines(1, [line(None), line(Some("tweezers"))])
        .unwrap();
    assert!(matches!(
        round_trip(&target, other_rules.qudit_handle(0).unwrap()),
        Err(BuildError::QuantumSystemMismatch { carrier: 0, .. })
    ));
    let cleared = configured.with_controller_move_lines(1, []).unwrap();
    assert!(
        cleared
            .target()
            .unwrap()
            .controller_move_lines(1)
            .next()
            .is_none()
    );
    let duplicate = configured
        .with_controller_move_lines(1, [line(Some("tweezers")), line(Some("tweezers"))])
        .err()
        .unwrap();
    assert_eq!(
        duplicate.problems()[0].path,
        "control_system.controllers[1].move_lines"
    );

    source["control_system"]["controllers"][1]["move_lines"] = json!([{"name": "tweezers"}]);
    let file_error = QuantumSystem::from_dict(&source).err().unwrap();
    assert_eq!(
        Some(file_error.problems()[0].path.as_str()),
        expected["file_rejection"].as_str()
    );
}

#[test]
fn drive_and_readout_records_match_python_system_files() {
    let python: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_line_records.json"
    ))
    .unwrap();
    let drive = [
        DriveLine::new([0], DriveLineOptions::default()).unwrap(),
        DriveLine::new(
            [1],
            DriveLineOptions {
                line: LineOptions {
                    delay_ns: 4.0,
                    name: Some("ef".into()),
                    transition: Some([1, 2]),
                    max_instructions: Some(12),
                    ..LineOptions::default()
                },
                amplitude_scale_rad_per_ns: Some(0.15),
                max_slew_per_ns: Some(f64::INFINITY),
                max_frequency_offset_hz: Some(0.0),
                reaches_moving: true,
                calibrations: vec![
                    json!({
                        "gate": "x90", "transition": [1, 2], "duration_ns": 40.0,
                        "sigma_ns": 10.0, "amplitude": 0.2, "beta_ns": 0.0, "phase_rad": 0.0,
                    }),
                    json!({"gate": "z", "transition": [1, 2], "phase_rad": std::f64::consts::PI}),
                ],
                feedback_from: Some(vec![
                    ReadoutSource::Name("feed".into()),
                    ReadoutSource::Qudit(1),
                    ReadoutSource::Name("feed".into()),
                ]),
                ..DriveLineOptions::default()
            },
        )
        .unwrap(),
        DriveLine::new(
            [2, 3],
            DriveLineOptions {
                line: LineOptions {
                    max_concurrent_tones: 2,
                    ..LineOptions::default()
                },
                ..DriveLineOptions::default()
            },
        )
        .unwrap(),
        DriveLine::new(
            [4, 5],
            DriveLineOptions {
                line: LineOptions {
                    name: Some("lab's global".into()),
                    ..LineOptions::default()
                },
                broadcast: true,
                frequency_hz: Some(5.1e9),
                ..DriveLineOptions::default()
            },
        )
        .unwrap(),
    ];
    let readout = [
        ReadoutLine::new(
            [1],
            LineOptions::default(),
            Some(ReadoutReturnDelay::Uniform(9.0)),
        )
        .unwrap(),
        ReadoutLine::new(
            [3, 2],
            LineOptions {
                delay_ns: 2.5,
                max_concurrent_tones: 2,
                name: Some("feed".into()),
                transition: Some([0, 2]),
                max_instructions: Some(16),
            },
            Some(ReadoutReturnDelay::PerQudit(BTreeMap::from([(2, 15.0)]))),
        )
        .unwrap(),
        ReadoutLine::new(
            [4, 5],
            LineOptions::default(),
            Some(ReadoutReturnDelay::PerQudit(BTreeMap::from([
                (4, 8.0),
                (5, 8.0),
            ]))),
        )
        .unwrap(),
    ];
    let lines = json!({
        "drive_lines": drive.iter().map(DriveLine::as_dict).collect::<Vec<_>>(),
        "readout_lines": readout.iter().map(ReadoutLine::as_dict).collect::<Vec<_>>(),
    });
    assert_eq!(lines["drive_lines"], python["drive_lines"]);
    assert_eq!(lines["readout_lines"], python["readout_lines"]);
    assert_eq!(drive[0].qudit(), Some(0));
    assert_eq!(readout[0].qudit(), Some(1));
    assert_eq!(drive[2].qudit(), None);
    assert_eq!(readout[1].qudits(), &[3, 2]);
    assert_eq!(readout[1].qudit(), None);
    assert_eq!(
        readout[1].return_delay_ns(),
        &BTreeMap::from([(2, 15.0), (3, 0.0)])
    );

    let qudits = (0..6)
        .map(|index| {
            json!({"index": index, "frequency_hz": 5.0e9, "anharmonicity_hz": -2.0e8,
                   "t1_us": 0.0, "t2_star_us": 0.0})
        })
        .collect::<Vec<_>>();
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "physical controller lines",
        "qudits": qudits,
        "control_system": {"controllers": [lines]},
    }))
    .unwrap();
    for (index, expected) in drive.into_iter().enumerate() {
        assert_eq!(
            system.controller_drive_line(0, index).unwrap(),
            Some(expected)
        );
    }
    for (index, expected) in readout.into_iter().enumerate() {
        assert_eq!(
            system.controller_readout_line(0, index).unwrap(),
            Some(expected)
        );
    }
    assert!(system.controller_drive_line(0, 4).unwrap().is_none());
    assert!(system.controller_readout_line(1, 0).unwrap().is_none());
}

#[test]
fn readout_line_role_defaults_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let reference: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_line_records.json"
    ))?;
    let case = &reference["readout_role"];
    let line = ReadoutLine::from_dict(&case["explicit"])?;
    assert_eq!(line.as_dict(), case["record"]);
    assert_eq!(
        json!({
            "broadcast": line.broadcast(),
            "frequency_hz": line.frequency_hz(),
            "amplitude_scale_rad_per_ns": line.amplitude_scale_rad_per_ns(),
            "max_slew_per_ns": line.max_slew_per_ns(),
            "max_frequency_offset_hz": line.max_frequency_offset_hz(),
            "feedback_from": line.feedback_from(),
            "reaches_moving": line.reaches_moving(),
        }),
        case["properties"]
    );
    let mut source: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/oscillator.system.json"
    ))?;
    let control = |record: &Value| json!({"controllers": [{"readout_lines": [record]}]});
    source["control_system"] = control(&case["explicit"]);
    let system = QuantumSystem::from_dict(&source)?;
    assert_eq!(system.controller_readout_line(0, 0)?, Some(line));
    assert_eq!(
        system.as_dict()["control_system"]["controllers"][0]["readout_lines"][0],
        case["record"]
    );
    source["control_system"] = control(&case["record"]);
    let plain = QuantumSystem::from_dict(&source)?;
    assert_eq!(
        system.target()?.canonical_json(),
        plain.target()?.canonical_json()
    );

    for rejected in case["rejected"].as_array().unwrap() {
        let mut invalid = case["record"].clone();
        invalid
            .as_object_mut()
            .unwrap()
            .extend(rejected.as_object().unwrap().clone());
        assert!(ReadoutLine::from_dict(&invalid).is_err(), "{rejected}");
        source["control_system"] = control(&invalid);
        assert!(QuantumSystem::from_dict(&source).is_err(), "{rejected}");
    }
    Ok(())
}

#[test]
fn malformed_physical_lines_are_refused() {
    for record in [
        json!(-1),
        json!({"qudits": [1, true]}),
        json!({"qudits": [1, 1]}),
        json!({"qudits": [1, 2], "max_concurrent_tones": 3}),
        json!({"qudit": 1, "delay_ns": -2}),
        json!({"qudit": 1, "transition": [2, 1]}),
        json!({"qudits": [1], "broadcast": true}),
        json!({"qudits": [1, 2], "frequency_hz": 5e9}),
        json!({"qudit": 1, "max_slew_per_ns": 0}),
        json!({"qudit": 1, "max_frequency_offset_hz": "-inf"}),
        json!({"qudit": 1, "max_instructions": 0}),
        json!({"qudit": 1, "feedback_from": [-1]}),
    ] {
        assert!(DriveLine::from_dict(&record).is_err(), "{record}");
    }
    for record in [
        json!({"qudits": [1, 2], "broadcast": true}),
        json!({"qudit": 1, "max_slew_per_ns": "inf"}),
        json!({"qudit": 1, "return_delay_ns": {"2": 8}}),
        json!({"qudit": 1, "return_delay_ns": -1}),
    ] {
        assert!(ReadoutLine::from_dict(&record).is_err(), "{record}");
    }
}

#[test]
fn physical_lines_display_like_python() {
    let python: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_line_records.json"
    ))
    .unwrap();
    for (record, expected) in python["drive_lines"]
        .as_array()
        .unwrap()
        .iter()
        .zip(python["display"]["drive_lines"].as_array().unwrap())
    {
        let line = DriveLine::from_dict(record).unwrap();
        assert_eq!(line.to_string(), expected.as_str().unwrap());
    }
    for (record, expected) in python["readout_lines"]
        .as_array()
        .unwrap()
        .iter()
        .zip(python["display"]["readout_lines"].as_array().unwrap())
    {
        let line = ReadoutLine::from_dict(record).unwrap();
        assert_eq!(line.to_string(), expected.as_str().unwrap());
    }
}

#[cudaq_pulse::kernel]
fn named_readout() -> cudaq_pulse::BuildResult<()> {
    let carrier = qudit(0)?;
    let mut line = readout_line_named(&carrier, "r12")?;
    readout(&mut line, square(40, 0.05)?)?;
    Ok(())
}

#[cudaq_pulse::kernel]
fn default_readout() -> cudaq_pulse::BuildResult<()> {
    let carrier = qudit(0)?;
    let mut line = readout_line(&carrier)?;
    readout(&mut line, square(40, 0.05)?)?;
    Ok(())
}

#[test]
fn named_readout_acquires_a_distinct_probe_without_retuning() {
    use cudaq_pulse::{CompileOptions, Target, compile};

    let mut document: Value = serde_json::from_str(include_str!(
        "../../../examples/rust/targets/qutrit_second_line.json"
    ))
    .unwrap();
    let lines = |document: &mut Value, records| {
        document["control_system"]["controllers"][0]["limits"]["readout_lines"] = records;
    };
    lines(
        &mut document,
        json!([0, {"qudit": 0, "name": "r12", "transition": [1, 2]}]),
    );
    let target = Target::from_json(document.to_string()).unwrap();
    let compiled = compile(&named_readout(&target).unwrap(), &CompileOptions::default()).unwrap();
    let mlir = compiled.mlir().unwrap();
    assert!(mlir.contains("line = 1 : i64"), "{mlir}");
    assert!(mlir.contains("transition = array<i64: 1, 2>"), "{mlir}");
    let expected = target.readout_frequencies_hz()[0];
    let program = compiled.lower(&[]).unwrap();
    let detail = program.detail().unwrap();
    assert!(
        detail
            .pulses
            .iter()
            .any(|pulse| { pulse.qudit == Some(0) && pulse.frequency_hz == Some(expected) })
    );

    lines(
        &mut document,
        json!([{"qudit": 0, "name": "r01"}, {"qudit": 0, "name": "r12", "transition": [1, 2]}]),
    );
    let target = Target::from_json(document.to_string()).unwrap();
    assert!(matches!(
        default_readout(&target).err(),
        Some(cudaq_pulse::BuildError::InvalidInput(message)) if message.contains("choose one by name")
    ));

    lines(
        &mut document,
        json!([{"qudit": 0, "name": "r12", "transition": [1, 2]}]),
    );
    let target = Target::from_json(document.to_string()).unwrap();
    let compiled = compile(
        &default_readout(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap();
    assert!(
        compiled
            .mlir()
            .unwrap()
            .contains("transition = array<i64: 1, 2>")
    );

    lines(
        &mut document,
        json!([{"qudit": 0, "name": "r12", "transition": [5, 6]}]),
    );
    let target = Target::from_json(document.to_string()).unwrap();
    assert!(matches!(
        named_readout(&target).err(),
        Some(cudaq_pulse::BuildError::InvalidInput(message)) if message.contains("transition this carrier does not have")
    ));
}

#[cudaq_pulse::kernel]
fn shared_named_readout() -> cudaq_pulse::BuildResult<()> {
    let mut lines = readout_lines_named("feed")?;
    let mut first = lines.remove(0);
    let mut second = lines.remove(0);
    readout(&mut first, square(40, 0.05)?)?;
    readout(&mut second, square(60, 0.05)?)?;
    Ok(())
}

#[test]
fn acquiring_a_shared_readout_by_name_keeps_carrier_order() {
    use cudaq_pulse::{CompileOptions, Target, compile};

    let mut document: Value = serde_json::from_str(include_str!(
        "../../../examples/rust/targets/qutrit_second_line.json"
    ))
    .unwrap();
    document["layout"] = json!([0, 1]);
    document["control_system"]["line_owners"] = json!([
        {"controller": 0, "qudit": 0, "role": "drive"},
        {"controller": 0, "qudit": 1, "role": "drive"},
        {"controller": 0, "qudit": 0, "role": "readout"},
        {"controller": 0, "qudit": 1, "role": "readout"},
    ]);
    document["control_system"]["controllers"][0]["limits"]["drive_lines"] = json!([0, 1]);
    document["control_system"]["controllers"][0]["limits"]["readout_lines"] =
        json!([{"qudits": [1, 0], "name": "feed", "max_concurrent_tones": 2}]);
    let target = Target::from_json(document.to_string()).unwrap();
    let program = compile(
        &shared_named_readout(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let pulses = program.detail().unwrap().pulses;
    let durations: BTreeMap<_, _> = pulses
        .iter()
        .map(|pulse| (pulse.qudit.unwrap(), pulse.duration_cycles.unwrap()))
        .collect();
    assert_eq!(durations, BTreeMap::from([(0, 60), (1, 40)]));
}

#[cudaq_pulse::kernel]
fn calibrated_named_drive() -> cudaq_pulse::BuildResult<()> {
    use cudaq_pulse::Gate;

    let carrier = qudit(0)?;
    let mut line = drive_line_named(&carrier, "ef")?;
    let rotation = drive_calibration(&line, Gate::Y90)?;
    drive_calibrated(&mut line, rotation)?;
    let phase = drive_calibration(&line, Gate::Z)?;
    drive_calibrated(&mut line, phase)?;
    let fallback = drive_calibration(&line, Gate::X90, [0, 1])?;
    drive_calibrated(&mut line, fallback)?;
    Ok(())
}

#[test]
fn named_drive_calibration_playback_matches_python() {
    use cudaq_pulse::{CompileOptions, Target, compile, export::sample_waveform};
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct Case {
        drive_lines: Value,
        pulses: Vec<Pulse>,
    }

    #[derive(Deserialize)]
    struct Pulse {
        duration_cycles: i64,
        frequency_hz: f64,
        phase_rad: f64,
        center: [f64; 2],
    }

    let cases: Vec<Case> = serde_json::from_str(include_str!(
        "../../../tests/parity/named_drive_calibration.json"
    ))
    .unwrap();
    let target: Value = serde_json::from_str(include_str!(
        "../../../examples/rust/targets/qutrit_second_line.json"
    ))
    .unwrap();
    for case in cases {
        let mut document = target.clone();
        document["control_system"]["controllers"][0]["limits"]["drive_lines"] = case.drive_lines;
        let target = Target::from_json(document.to_string()).unwrap();
        let program = compile(
            &calibrated_named_drive(&target).unwrap(),
            &CompileOptions::default(),
        )
        .unwrap()
        .lower(&[])
        .unwrap();
        let detail = program.detail().unwrap();
        assert_eq!(detail.pulses.len(), case.pulses.len());
        for (actual, expected) in detail.pulses.iter().zip(case.pulses) {
            assert_eq!(actual.duration_cycles, Some(expected.duration_cycles));
            assert!((actual.frequency_hz.unwrap() - expected.frequency_hz).abs() < 1e-6);
            assert!((actual.phase_rad.unwrap() - expected.phase_rad).abs() < 1e-12);
            let waveform = detail.waveform(actual.waveform.unwrap()).unwrap();
            let sampled = sample_waveform(waveform, expected.duration_cycles, 1, 1).unwrap();
            let center = expected.duration_cycles as usize / 2;
            assert!((sampled.re[center] - expected.center[0]).abs() < 1e-12);
            assert!((sampled.im[center] - expected.center[1]).abs() < 1e-12);
        }
    }
}

#[cudaq_pulse::kernel]
fn calibrate_broadcast_placements() -> cudaq_pulse::BuildResult<()> {
    use cudaq_pulse::Gate;

    let carrier = qudit(1)?;
    let mut red = broadcast_drive_line_named("red")?;
    let mut blue = drive_line_named(&carrier, "blue")?;
    let x = drive_calibration(&red, Gate::X)?;
    let y90 = drive_calibration(&blue, Gate::Y90)?;
    drive_calibrated(&mut red, x)?;
    sync(&mut red, &mut blue)?;
    drive_calibrated(&mut blue, y90)?;
    Ok(())
}

#[cudaq_pulse::kernel]
fn calibrate_broadcast_from_its_members() -> cudaq_pulse::BuildResult<()> {
    use cudaq_pulse::Gate;

    let mut beam = broadcast_drive_line_named("red")?;
    let x = drive_calibration(&beam, Gate::X)?;
    drive_calibrated(&mut beam, x)
}

#[test]
fn named_broadcast_placements_and_calibrations_match_python() {
    use cudaq_pulse::{
        CompileOptions, Kernel, Target, compile,
        export::{ExportOptions, Waveform, sample_waveform},
    };
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/named_broadcast_calibration.json"
    ))
    .unwrap();
    let mut document: Value = serde_json::from_str(include_str!(
        "../../../examples/rust/targets/qutrit_second_line.json"
    ))
    .unwrap();
    document["layout"] = json!([0, 1]);
    document["control_system"]["line_owners"] = json!([
        {"controller": 0, "qudit": 0, "role": "drive"},
        {"controller": 0, "qudit": 1, "role": "drive"},
        {"controller": 0, "qudit": 0, "role": "readout"},
        {"controller": 0, "qudit": 1, "role": "readout"},
    ]);
    document["control_system"]["controllers"][0]["limits"]["drive_lines"] =
        fixture["drive_lines"].clone();
    document["control_system"]["controllers"][0]["limits"]["readout_lines"] = json!([0, 1]);
    let target = Target::from_json(document.to_string()).unwrap();
    let check = |kernel: Kernel<'_>, target: &Target, expected: &Value| {
        let program = compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let export: Value = serde_json::from_slice(
            &program
                .export_v1(&ExportOptions::new("broadcast", target), None)
                .unwrap(),
        )
        .unwrap();
        let drives: Vec<_> = export["events"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|event| event["kind"] == "drive")
            .collect();
        let expected = expected.as_array().unwrap();
        assert_eq!(drives.len(), expected.len());
        for (actual, expected) in drives.into_iter().zip(expected) {
            for field in ["line", "qudits", "duration_cycles", "frequency_hz"] {
                assert_eq!(
                    actual[field], expected[field],
                    "broadcast event field {field}"
                );
            }
            let duration = actual["duration_cycles"].as_i64().unwrap();
            let waveform: Waveform = serde_json::from_value(actual["waveform"].clone()).unwrap();
            let sampled = sample_waveform(&waveform, duration, 1, 1).unwrap();
            let center = duration as usize / 2;
            assert!((sampled.re[center] - expected["center"][0].as_f64().unwrap()).abs() < 1e-12);
            assert!((sampled.im[center] - expected["center"][1].as_f64().unwrap()).abs() < 1e-12);
        }
    };
    check(
        calibrate_broadcast_placements(&target).unwrap(),
        &target,
        &fixture["events"],
    );
    let target = QuantumSystem::from_dict(&fixture["consistent_system"])
        .unwrap()
        .target()
        .unwrap();
    check(
        calibrate_broadcast_from_its_members(&target).unwrap(),
        &target,
        &fixture["consistent_events"],
    );
    let target = QuantumSystem::from_dict(&fixture["inconsistent_system"])
        .unwrap()
        .target()
        .unwrap();
    assert!(matches!(
        calibrate_broadcast_from_its_members(&target).err(),
        Some(cudaq_pulse::BuildError::Calibration(message))
            if message.contains("do not publish the same drive calibration")
    ));
}

#[cudaq_pulse::kernel]
fn expand_named_drives() -> cudaq_pulse::BuildResult<()> {
    let mut shared = drive_lines_named("dual")?;
    let mut solo = drive_lines_named("solo")?.remove(0);
    let mut first = shared.remove(0);
    let mut second = shared.remove(0);
    drive(&mut first, square(40, 0.01)?)?;
    drive(&mut second, square(60, 0.02)?)?;
    drive(&mut solo, square(20, 0.03)?)
}

#[test]
fn acquiring_named_dedicated_and_shared_drives_preserves_carrier_order() {
    use cudaq_pulse::{CompileOptions, Target, compile};

    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/named_broadcast_calibration.json"
    ))
    .unwrap();
    let mut target: Value = serde_json::from_str(include_str!(
        "../../../examples/rust/targets/qutrit_second_line.json"
    ))
    .unwrap();
    target["layout"] = json!([0, 1, 2]);
    target["control_system"]["controllers"][0]["limits"]["drive_lines"] =
        fixture["whole_drive_lines"].clone();
    target["control_system"]["controllers"][0]["limits"]["readout_lines"] = json!([0, 1, 2]);
    target["control_system"]["line_owners"] = json!([
        {"controller": 0, "qudit": 0, "role": "drive"},
        {"controller": 0, "qudit": 1, "role": "drive"},
        {"controller": 0, "qudit": 2, "role": "drive"},
        {"controller": 0, "qudit": 0, "role": "readout"},
        {"controller": 0, "qudit": 1, "role": "readout"},
        {"controller": 0, "qudit": 2, "role": "readout"},
    ]);
    let target = Target::from_json(target.to_string()).unwrap();
    let program = compile(
        &expand_named_drives(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let pulses = program.detail().unwrap().pulses;
    let durations: BTreeMap<_, _> = pulses
        .iter()
        .map(|pulse| (pulse.qudit.unwrap(), pulse.duration_cycles.unwrap()))
        .collect();
    let expected: BTreeMap<i64, i64> =
        serde_json::from_value(fixture["whole_durations"].clone()).unwrap();
    assert_eq!(durations, expected);
}

#[cudaq_pulse::kernel]
fn run_named_lines_across_controllers() -> cudaq_pulse::BuildResult<()> {
    let mut left = drive_lines_named("left")?.remove(0);
    let mut right = drive_lines_named("right")?.remove(0);
    let mut capture_left = readout_lines_named("capture_left")?.remove(0);
    let mut capture_right = readout_lines_named("capture_right")?.remove(0);
    drive(&mut left, square(40, 0.01)?)?;
    drive(&mut right, square(60, 0.02)?)?;
    readout(&mut capture_left, square(18, 0.03)?)?;
    readout(&mut capture_right, square(22, 0.04)?)?;
    Ok(())
}

#[test]
fn named_lines_match_python_across_controller_clocks() {
    use cudaq_pulse::{CompileOptions, Target, compile, export::ExportOptions};

    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/named_multicontroller_lines.json"
    ))
    .unwrap();
    let target = Target::from_json(fixture["target"].to_string()).unwrap();
    let program = compile(
        &run_named_lines_across_controllers(&target).unwrap(),
        &CompileOptions::default(),
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let mut details = Vec::new();
    for controller in 0..2 {
        let export = program
            .export_v1(
                &ExportOptions::new("named lines", &target),
                Some(controller),
            )
            .unwrap();
        let export: Value = serde_json::from_slice(&export).unwrap();
        for event in export["events"].as_array().unwrap() {
            let kind = event["kind"].as_str().unwrap();
            if matches!(kind, "drive" | "readout") {
                details.push((
                    controller,
                    kind.to_owned(),
                    event["qudit"].as_i64().unwrap(),
                    event["duration_cycles"].as_i64().unwrap(),
                ));
            }
        }
    }
    details.sort_unstable();
    let expected: Vec<(usize, String, i64, i64)> =
        serde_json::from_value(fixture["details"].clone()).unwrap();
    assert_eq!(details, expected);
}
