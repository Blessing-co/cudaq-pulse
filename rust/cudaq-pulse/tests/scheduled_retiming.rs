// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, CompileOptions, IrLevel, LoadValue, Param, Schedule, Target, compile, kernel,
};
use serde_json::{Value, json};

#[kernel]
fn waited() {
    let gap = Param::<f64>::new(0, "gap");
    let carrier = qudit(0)?;
    let mut control = drive_line(&carrier)?;
    let mut acquire = readout_line(&carrier)?;
    drive(&mut control, square(8, 0.1)?)?;
    variable_wait(&mut control, gap.expr(), 8, Some(80))?;
    sync(&mut control, &mut acquire)?;
    readout(&mut acquire, square(40, 0.05)?)?;
}

fn target_with_drive_delay(delay_ns: u32) -> Target {
    let fixture: Value =
        serde_json::from_str(include_str!("../../../tests/parity/line_delays.json")).unwrap();
    let mut target = fixture["single"]["target"].clone();
    let control = &mut target["control_system"];
    control["controllers"][0]["limits"]["drive_lines"][0]["delay_ns"] = json!(delay_ns);
    let drive = control["native"]["lines"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|line| line[0] == false && line[1] == 0)
        .unwrap();
    drive[3] = json!(delay_ns * 2);
    Target::from_json(target.to_string()).unwrap()
}

#[test]
fn new_delays_reuse_the_trace_with_the_same_schedule_as_a_fresh_compile() {
    let original = target_with_drive_delay(4);
    let updated = target_with_drive_delay(6);
    let trace = waited(&original).unwrap();
    for schedule in [
        Schedule::Asap,
        Schedule::Alap,
        Schedule::Rcp,
        Schedule::AlapRcp,
    ] {
        let options = CompileOptions {
            schedule,
            ..CompileOptions::default()
        };
        let first = compile(&trace, &options)
            .unwrap()
            .lower(&[Argument::Float(30.0)])
            .unwrap();
        let retimed = trace
            .reschedule_for_line_delays(&updated, &options)
            .unwrap()
            .unwrap();
        assert_eq!(retimed.compile_timings().trace_ms(), 0.0);
        let call = retimed.lower(&[Argument::Float(30.0)]).unwrap();
        let fresh = compile(&waited(&updated).unwrap(), &options)
            .unwrap()
            .lower(&[Argument::Float(30.0)])
            .unwrap();
        assert!(first.rescheduled() && !first.rescheduled_for_line_delays());
        assert!(call.rescheduled() && call.rescheduled_for_line_delays());
        assert!(!fresh.rescheduled_for_line_delays());
        assert_eq!(call.events(10).unwrap(), fresh.events(10).unwrap());
        assert_eq!(
            call.mlir(IrLevel::Pulse).unwrap(),
            fresh.mlir(IrLevel::Pulse).unwrap()
        );
        assert_ne!(call.events(10).unwrap(), first.events(10).unwrap());
        let alternate = call.rebind(&[("gap", LoadValue::Float(38.0))]).unwrap();
        assert!(alternate.rescheduled_for_line_delays());
        assert!(
            trace
                .reschedule_for_line_delays(&original, &options)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn a_change_to_a_nondelay_setting_needs_a_new_trace() {
    let original = target_with_drive_delay(4);
    let updated = target_with_drive_delay(6);
    let mut changed: Value = serde_json::from_str(&updated.canonical_json()).unwrap();
    changed["control_system"]["controllers"][0]["limits"]["max_pulses"] = json!(1000);
    let changed = Target::from_json(changed.to_string()).unwrap();
    let trace = waited(&original).unwrap();
    assert!(
        trace
            .reschedule_for_line_delays(&changed, &CompileOptions::default())
            .unwrap()
            .is_none()
    );
}
