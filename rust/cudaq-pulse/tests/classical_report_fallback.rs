// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use cudaq_pulse::{
    BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalFunction, ClassicalType,
    CompileOptions, EventLayout, LoopMode, Schedule, Target, compile, export::ControllerCall,
    kernel,
};
use serde_json::Value;

#[kernel]
fn feedback(decide: &ClassicalFunction, trips: i64) -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut drive_line = drive_line(&qudit)?;
    let mut readout_line = readout_line(&qudit)?;
    let measurement = readout(&mut readout_line, square(40, 0.1)?)?;
    let mut pending = submit_classical(decide, &[ClassicalArgument::Measurements(&[measurement])])?;
    let reply = wait_classical(&mut pending, None)?;
    let [ClassicalAnswer::Number(amplitude)] = reply.answers.as_slice() else {
        unreachable!("decide returns one numeric answer");
    };
    drive(&mut drive_line, square(40, amplitude.clone())?)?;
    repeat(0..trips, LoopMode::Recorded, {
        drive(&mut drive_line, square(40, 0.1)?)?;
    })
}

#[test]
fn scheduled_classical_report_matches_python_flat_fallback() {
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/classical_report_fallback.json"
    ))
    .unwrap();
    let dispatch_key = expected["dispatch_key"].as_u64().unwrap();
    let expected: ControllerCall = serde_json::from_value(expected).unwrap();
    let mut decide = ClassicalFunction::new("decide__1", 200.0);
    decide.args = vec![ClassicalType::Bits(1)];
    decide.results = vec![ClassicalType::F64];
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };

    // The report expands the short loop and uses compact exposure for the
    // long loop. Both must agree with Python's full event walk.
    for (trips, layout) in [(4, EventLayout::Flat), (10_001, EventLayout::Loops)] {
        let kernel = feedback(&target, &decide, trips).unwrap();
        let program = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
        assert_eq!(program.events(10_000).unwrap().layout, layout);
        let report = program.classical_report().unwrap();
        let [entry] = report.as_slice() else {
            panic!("expected one classical call");
        };
        assert_eq!(entry.call, expected);
        assert_eq!(u64::from(entry.dispatch_key), dispatch_key);
    }
}
