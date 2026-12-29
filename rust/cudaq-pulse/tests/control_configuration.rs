// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::system::{QuantumSystem, SystemError};
use cudaq_pulse::{
    BuildResult, CompileOptions, Schedule, compile,
    controller::{
        Capability, CouplingLine, CouplingLineOptions, OpClass, PeerLatency, Processor,
        ProcessorLink, UpdateBus,
    },
    kernel,
};
use serde_json::{Value, json};

#[test]
fn control_system_and_controller_display_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/control_configuration.json"
    ))
    .unwrap();
    let source: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/oscillator.system.json"
    ))
    .unwrap();
    for (name, case) in fixture["display"].as_object().unwrap() {
        let mut document = source.clone();
        if let Some(tunings) = case.get("tunings") {
            document["tunings"] = tunings.clone();
        }
        document["control_system"] = case.get("record").unwrap_or(&fixture["control"]).clone();
        let system = QuantumSystem::from_dict(&document).unwrap();
        let control = system.control_configuration().unwrap();
        assert_eq!(control.to_string(), case["control"], "{name}");
        let controllers: Vec<_> = control
            .controllers()
            .map(|value| value.to_string())
            .collect();
        assert_eq!(json!(controllers), case["controllers"], "{name}");
        let links: std::collections::BTreeMap<_, _> = control
            .links()
            .map(|result| {
                let (name, link) = result.unwrap();
                (name, link.to_string())
            })
            .collect();
        assert_eq!(json!(links), case["links"], "{name}");
        for (link_name, expected) in case["links"].as_object().unwrap() {
            let link = control.link(link_name).unwrap().unwrap();
            assert_eq!(link.to_string(), *expected, "{name}/{link_name}");
            assert_eq!(
                link,
                cudaq_pulse::classical::Link::from_dict(
                    &document["control_system"]["links"][link_name]
                )
                .unwrap(),
                "{name}/{link_name}",
            );
        }
    }
}

#[test]
fn malformed_controller_fields_cannot_reach_typed_accessors() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/control_configuration.json"
    ))
    .unwrap();
    let mut original: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/oscillator.system.json"
    ))
    .unwrap();
    original["control_system"] = fixture["control"].clone();
    for (pointer, value, location) in [
        (
            "/control_system/controllers/0/supports",
            json!(["no_such_capability"]),
            "control_system.controllers[0].supports",
        ),
        (
            "/control_system/controllers/0/detectors",
            json!({"0": "not a detector number"}),
            "control_system.controllers[0].detectors.0",
        ),
        (
            "/control_system/controllers/0/max_line_instructions",
            json!({"readout": -1}),
            "control_system.controllers[0].max_line_instructions.readout",
        ),
        (
            "/qudits/0/frequency_hz",
            json!(-1e300),
            "qudits[0].frequency_hz",
        ),
        (
            "/qudits/0/readout/frequency_hz",
            json!(-1e300),
            "qudits[0].readout.frequency_hz",
        ),
    ] {
        let mut document = original.clone();
        *document.pointer_mut(pointer).unwrap() = value;
        let Err(SystemError::Definition(problems)) = QuantumSystem::from_dict(&document) else {
            panic!("{pointer} must be rejected by the system reader");
        };
        assert!(problems.iter().any(|problem| problem.path == location));
    }
}

#[test]
fn typed_control_configuration_matches_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/control_configuration.json"
    ))
    .unwrap();
    let expected = &fixture["control"];
    let mut document: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/oscillator.system.json"
    ))
    .unwrap();
    document["control_system"] = expected.clone();
    let system = QuantumSystem::from_dict(&document).unwrap();
    let control = system.control_configuration().unwrap();
    assert_eq!(&control.as_dict(), expected);
    assert_eq!(
        json!(control.reference_clock_ghz()),
        expected["reference_clock_ghz"]
    );
    assert_eq!(
        json!(control.max_concurrent_drives()),
        expected["max_concurrent_drives"]
    );
    assert_eq!(
        json!(control.max_concurrent_readouts()),
        expected["max_concurrent_readouts"]
    );
    assert_eq!(
        json!(control.line_switch_penalty_cycles()),
        expected["line_switch_penalty_cycles"]
    );
    assert!(control.controller(1).is_none());

    let controllers: Vec<_> = control.controllers().collect();
    assert_eq!(
        controllers.len(),
        expected["controllers"].as_array().unwrap().len()
    );
    let controller = controllers[0];
    assert_eq!(controller.as_dict(), expected["controllers"][0]);
    assert_eq!(
        json!(controller.detectors()),
        expected["controllers"][0]["detectors"]
    );
    assert_eq!(
        json!(controller.max_line_instructions()),
        expected["controllers"][0]["max_line_instructions"]
    );
    assert_eq!(
        json!(controller.supports().unwrap()),
        expected["controllers"][0]["supports"]
    );
    for (name, enabled) in fixture["supports"].as_object().unwrap() {
        let capability: Capability = serde_json::from_value(json!(name)).unwrap();
        assert_eq!(capability.to_string(), *name);
        assert_eq!(json!(controller.supports_capability(capability)), *enabled);
    }
    assert_eq!(controller.settings().unwrap().clock_ghz, Some(2.0));
    let drives: Vec<_> = controller
        .drive_lines()
        .map(|line| line.unwrap().as_dict())
        .collect();
    let readouts: Vec<_> = controller
        .readout_lines()
        .map(|line| line.unwrap().as_dict())
        .collect();
    assert_eq!(json!(drives), expected["controllers"][0]["drive_lines"]);
    assert_eq!(json!(readouts), expected["controllers"][0]["readout_lines"]);
    let buses: Vec<_> = controller.update_buses().collect::<Result<_, _>>().unwrap();
    let bus = UpdateBus::new(vec![1, 0], vec![1], 4).unwrap();
    assert_eq!(buses, std::slice::from_ref(&bus));
    assert_eq!(bus.as_dict(), expected["controllers"][0]["update_buses"][0]);
    assert_eq!(bus.drive_lines(), &[1, 0]);
    assert_eq!(bus.readout_lines(), &[1]);
    assert_eq!(bus.cycles_per_update(), 4);
    assert_eq!(bus.to_string(), fixture["bus_repr"]);

    let processors = controller
        .processors()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let [processor] = processors.as_slice() else {
        panic!("expected one controller processor");
    };
    assert_eq!(
        processor.as_dict(),
        expected["controllers"][0]["processors"][0]
    );
    assert_eq!(processor.to_string(), fixture["processor_repr"]);
    assert_eq!(
        processor.links(),
        [ProcessorLink::Name("zeta"), ProcessorLink::Id(1)]
    );
    assert_eq!(processor.clock_ghz(), Some(0.25));
    assert_eq!(processor.cycles_per_op().get(OpClass::Div), 4);
    assert_eq!(processor.cycles_per_op().get(OpClass::Add), 0);
    assert_eq!(processor.cycles_per_op().get(OpClass::Load), 1);
    assert_eq!(
        processor.unsupported().collect::<Vec<_>>(),
        [OpClass::Loop, OpClass::Sqrt]
    );
    assert!(!processor.loops());
    assert!(processor.fixed_cost_only());
    assert_eq!(
        processor.dispatch_keys().collect::<Vec<_>>(),
        [("measure", 3)]
    );
    assert_eq!(processor.static_limits().max_state_bytes_total, Some(50));
    assert_eq!(processor.traffic_limits().max_bytes_per_shot, Some(1200));

    let default = Processor::from_dict(&json!({})).unwrap();
    assert_eq!(default.as_dict(), fixture["processor_default"][0]);
    assert_eq!(default.to_string(), fixture["processor_default"][1]);
    for invalid in [
        json!({"clock_ghz": 0}),
        json!({"links": ["a", "a"]}),
        json!({"links": ["bad-name"]}),
        json!({"links": [false]}),
        json!({"cycles_per_op": {"div": 3}, "unsupported": ["div"]}),
        json!({"dispatch_keys": {"a": 1, "b": 1}}),
        json!({"dispatch_keys": {"measure": u64::MAX}}),
        json!({"unsupported": ["no_such_operation"]}),
        json!({"fixed_cost_only": "true"}),
        json!({"max_concurrent_calls": null}),
    ] {
        assert!(Processor::from_dict(&invalid).is_err(), "{invalid}");
    }

    let links: Vec<_> = control.links().collect::<Result<_, _>>().unwrap();
    assert_eq!(
        json!(links.iter().map(|(name, _)| name).collect::<Vec<_>>()),
        fixture["link_order"]
    );
    for (name, link) in links {
        let mut record = link.cost();
        if let Some(controllers) = link.controllers() {
            record["controllers"] = json!(controllers);
        }
        assert_eq!(record, expected["links"][name]);
        assert_eq!(control.link(name).unwrap(), Some(link));
    }

    for (name, drive, readout, cycles) in [
        ("no_lines", vec![], vec![], 1),
        ("negative_carrier", vec![-1], vec![], 1),
        ("repeated_carrier", vec![], vec![1, 1], 1),
        ("zero_cycles", vec![], vec![0], 0),
    ] {
        let error = UpdateBus::new(drive, readout, cycles).unwrap_err();
        assert_eq!(error.to_string(), fixture["failures"][name]);
    }

    document["control_system"]["controllers"][0]["supports"] =
        json!(["play", "play", "runtime_frame_update"]);
    let legacy = QuantumSystem::from_dict(&document).unwrap();
    let legacy_control = legacy.control_configuration().unwrap();
    assert_eq!(
        legacy_control.controller(0).unwrap().supports(),
        Some(vec![
            Capability::Play,
            Capability::RuntimeFrequency,
            Capability::RuntimePhase
        ]),
    );
}

#[test]
fn coupling_line_configuration_matches_python_through_compilation() {
    #[kernel]
    fn baseband() -> BuildResult<()> {
        let first = qudit(0)?;
        let second = qudit(1)?;
        let mut local = coupling_line(&[first])?;
        let mut pair = coupling_line(&[second, first])?;
        drive_coupling(&mut local, square(40, 0.05)?)?;
        drive_coupling(&mut pair, square(40, -0.025)?)
    }

    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/coupling_line_configuration.json"
    ))
    .unwrap();
    for (name, case) in fixture["cases"].as_object().unwrap() {
        let system = QuantumSystem::from_dict(&case["system"]).unwrap();
        let target = system.target().unwrap();
        let document: Value = serde_json::from_str(&target.canonical_json()).unwrap();
        assert_eq!(document["coupling_lines"], case["lines"], "{name}");
        let program = compile(
            &baseband(&target).unwrap(),
            &CompileOptions {
                schedule: Schedule::Asap,
                ..CompileOptions::default()
            },
        )
        .unwrap()
        .lower(&[])
        .unwrap();
        let schedule = program.events(100).unwrap();
        let events = schedule
            .root_events()
            .iter()
            .map(|event| {
                json!([
                    event.operation(),
                    event.line(),
                    event.qudit(),
                    event.start(),
                    event.duration_cycles()
                ])
            })
            .collect::<Vec<_>>();
        assert_eq!(json!(events), case["schedule"], "{name}");
        if let Some(control) = system.control_configuration() {
            let configured = control
                .controller(0)
                .unwrap()
                .coupling_lines()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            assert_eq!(
                json!(
                    configured
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                ),
                fixture["display"]
            );
            let options = configured[0].options();
            assert_eq!(options.amplitude_per_volt, Some(-0.25));
            assert_eq!(options.max_volts, Some(2.0));
            assert_eq!(options.max_volts_per_ns, Some(1.0));
            assert_eq!(options.sample_rate_ghz, Some(1.0));
            assert_eq!(options.cycles_per_timestep, Some(4));
            assert_eq!(options.min_idle_cycles, Some(0));
            assert_eq!(options.min_pulse_cycles, Some(8));
            assert_eq!(options.max_pulse_cycles, Some(80));
            assert_eq!(options.waveform_memory_samples, Some(512));
            assert_eq!(configured[1].qudits(), &[0, 1]);
        }
    }
    let delayed = CouplingLine::from_dict(&fixture["delayed"]).unwrap();
    assert_eq!(delayed.options().delay_ns, 1.5);
    assert_eq!(delayed.as_dict(), fixture["delayed"]);
    assert!(CouplingLine::new([0, 0], CouplingLineOptions::default()).is_err());
    assert!(
        CouplingLine::new(
            [0],
            CouplingLineOptions {
                max_volts: Some(2.0),
                ..CouplingLineOptions::default()
            }
        )
        .is_err()
    );
}

#[test]
fn explicit_delayed_coupling_on_a_runtime_qudit_matches_static_python_placement() {
    use cudaq_pulse::{CouplingPlacement, IrLevel, export::LineRole};

    #[kernel]
    fn delayed(placement: CouplingPlacement) -> BuildResult<()> {
        let carrier = runtime_qudit(0)?;
        let mut coupled = coupling_line_with_placement(&[carrier], placement)?;
        let mut anchor = drive_line(&qudit(1)?)?;
        drive_coupling(&mut coupled, square(20, 0.1)?)?;
        drive(&mut anchor, square(24, 0.15)?)
    }

    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/coupling_line_configuration.json"
    ))
    .unwrap();
    let case = &fixture["delayed_coupling_placement"];
    let target = QuantumSystem::from_dict(&case["system"])
        .unwrap()
        .target()
        .unwrap();
    let placement = &case["placement"];
    let program = compile(
        &delayed(
            &target,
            CouplingPlacement {
                controller: placement["controller"].as_i64(),
                delay_cycles: placement["delay_cycles"].as_i64().unwrap(),
                grid_cycles: placement["grid_cycles"].as_u64().unwrap(),
            },
        )
        .unwrap(),
        &CompileOptions {
            schedule: Schedule::Asap,
            ..CompileOptions::default()
        },
    )
    .unwrap()
    .lower_placed(&[], &[0])
    .unwrap();
    let lines = program.lines().unwrap();
    let coupled = lines
        .iter()
        .find(|line| line.role == LineRole::Coupling)
        .unwrap();
    assert_eq!(coupled.qudits, [0]);
    assert_eq!(json!(coupled.controller), placement["controller"]);
    let delay = placement["delay_cycles"].as_i64().unwrap();
    assert!(
        program
            .mlir(IrLevel::Pulse)
            .unwrap()
            .contains(&format!("delay_cycles = {delay} : i64"))
    );
    let events = program.events(100).unwrap();
    let measured: Vec<_> = events
        .root_events()
        .iter()
        .map(|event| {
            json!([
                event.operation(),
                event.line(),
                event.qudit(),
                event.start(),
                event.duration_cycles()
            ])
        })
        .collect();
    assert_eq!(json!(measured), case["schedule"]);
}

#[test]
fn controller_coupling_line_replacement_matches_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/coupling_line_configuration.json"
    ))
    .unwrap();
    let declared = &fixture["cases"]["declared"];
    let system = QuantumSystem::from_dict(&declared["system"]).unwrap();
    let controller = system
        .control_configuration()
        .unwrap()
        .controller(0)
        .unwrap();
    let mut original = controller.as_dict();
    let mut lines = controller
        .coupling_lines()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();

    let cleared = system.with_controller_coupling_lines(0, []).unwrap();
    let clearing = original
        .as_object_mut()
        .unwrap()
        .remove("coupling_lines")
        .unwrap();
    assert_eq!(
        cleared
            .control_configuration()
            .unwrap()
            .controller(0)
            .unwrap()
            .as_dict(),
        original
    );
    assert_eq!(controller.as_dict()["coupling_lines"], clearing);

    lines.reverse();
    let restored = cleared
        .with_controller_coupling_lines(0, lines.clone())
        .unwrap();
    assert_eq!(restored.control_system(), system.control_system());
    assert_eq!(
        restored.target().unwrap().canonical_json(),
        system.target().unwrap().canonical_json()
    );

    let Err(duplicate) =
        system.with_controller_coupling_lines(0, [lines[0].clone(), lines[0].clone()])
    else {
        panic!("duplicate coupling outputs were accepted");
    };
    assert_eq!(
        duplicate.problems()[0].path,
        "control_system.controllers[0].coupling_lines[1]"
    );
    assert!(system.with_controller_coupling_lines(1, []).is_err());
}

#[test]
fn multi_controller_clock_placement_and_feedback_match_python() {
    #[kernel]
    fn feedback() {
        let first = qudit(0)?;
        let second = qudit(1)?;
        let mut r = readout_line(&first)?;
        let mut d = drive_line(&second)?;
        let result = readout(&mut r, square(16, 0.05)?)?;
        sync(&mut r, &mut d)?;
        if result {
            drive(&mut d, square(24, 0.1)?)?;
        }
    }

    let reference: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/multi_controller_system.json"
    ))
    .unwrap();
    for (name, case) in reference.as_object().unwrap() {
        let system = QuantumSystem::from_dict(&case["system"]).unwrap();
        assert_eq!(
            Some(system.clock_ghz()),
            case["clock_ghz"].as_f64(),
            "{name}"
        );
        let target = system.target().unwrap();
        let target_fields: Value = serde_json::from_str(&target.canonical_json()).unwrap();
        let actual = &target_fields["control_system"];
        for field in ["readout_latency_cycles", "line_owners", "links", "native"] {
            assert_eq!(actual[field], case["control"][field], "{name}.{field}");
        }
        assert_eq!(target_fields["line_grids"], case["line_grids"], "{name}");
        let program = compile(
            &feedback(&target).unwrap(),
            &CompileOptions {
                schedule: Schedule::Asap,
                ..CompileOptions::default()
            },
        )
        .unwrap()
        .lower(&[])
        .unwrap();
        let schedule = program.events(100).unwrap();
        let events = schedule
            .root_events()
            .iter()
            .map(|event| {
                json!([
                    event.operation(),
                    event.line(),
                    event.qudit(),
                    event.start(),
                    event.duration_cycles()
                ])
            })
            .collect::<Vec<_>>();
        assert_eq!(json!(events), case["schedule"], "{name}");
        assert_eq!(
            system
                .control_configuration()
                .unwrap()
                .controllers()
                .count(),
            2
        );
        let first = system.controller_settings(0).unwrap().unwrap();
        let second = system.controller_settings(1).unwrap().unwrap();
        assert_eq!(
            first.peer_latency_cycles,
            Some(PeerLatency::ByController([(1, 5)].into_iter().collect()))
        );
        assert_eq!(second.peer_latency_cycles, Some(PeerLatency::Uniform(3)));
    }

    let mut system = reference["shared_clock"]["system"].clone();
    system["control_system"]["controllers"][1]["drive_lines"] = json!([0]);
    assert!(QuantumSystem::from_dict(&system).is_err());
    system["control_system"] = json!({"controllers": [{}, {}]});
    let unwired = QuantumSystem::from_dict(&system).unwrap();
    assert_eq!(
        unwired
            .control_configuration()
            .unwrap()
            .controllers()
            .count(),
        2
    );
    let mut system = reference["independent_clocks"]["system"].clone();
    system["control_system"]["controllers"][1]["clock_ghz"] = json!(1.3);
    assert!(QuantumSystem::from_dict(&system).is_err());
}
