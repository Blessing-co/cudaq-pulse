// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Barrier;

use cudaq_pulse::{
    BuildInputs, Context, Error, ErrorCode, IrLevel, LoadOptions, Module, ReadOptions,
    ScheduleOptions,
};
use cudaq_pulse_sys as sys;
use serde_json::Value;

const REFERENCE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/parity/golden/dd_loop_n8.json"
));

#[test]
fn module_outlives_the_context_and_prints_python_reference_ir() {
    let reference: Value = serde_json::from_str(REFERENCE).unwrap();
    let words = reference["packed_words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| word.as_i64().unwrap())
        .collect::<Vec<_>>();
    let input = &reference["build_inputs"];
    let frequencies = frequency_table(&input["qubit_freqs"]);
    let readouts = frequency_table(&input["readout_freqs"]);
    let mut inputs = BuildInputs::new(
        input["clock_ghz"].as_f64().unwrap(),
        input["qudit_count"].as_i64().unwrap(),
        &frequencies,
    );
    inputs.name = input["name"].as_str();
    inputs.readout_frequencies_hz = Some(&readouts);
    let module = {
        let context = Context::acquire().unwrap();
        context.build(&words, &inputs).unwrap()
    };

    let packed = reference["mlir"]["packed"]["text"].as_str().unwrap();
    std::thread::scope(|scope| {
        let first = scope.spawn(|| module.print(IrLevel::Pulse).unwrap());
        let second = scope.spawn(|| module.print(IrLevel::Pulse).unwrap());
        assert_eq!(first.join().unwrap(), packed);
        assert_eq!(second.join().unwrap(), packed);
    });

    let passes = reference["passes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pass| pass.as_str().unwrap())
        .collect::<Vec<_>>();
    module.run_passes(&passes).unwrap();
    module.set_attributes("{}").unwrap();
    assert_eq!(
        module.print(IrLevel::Pulse).unwrap(),
        reference["mlir"]["optimized"]["text"].as_str().unwrap()
    );
    let bytecode = module.serialize().unwrap();
    let read = Module::read(&bytecode, &ReadOptions::default()).unwrap();
    assert_eq!(
        read.print(IrLevel::Pulse).unwrap(),
        module.print(IrLevel::Pulse).unwrap()
    );
}

fn frequency_table(table: &Value) -> Vec<f64> {
    table
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect()
}

#[test]
fn shared_context_builds_on_both_threads_and_returns_owned_modules() {
    let context = Context::acquire().unwrap();
    let start = Barrier::new(2);
    let options = ScheduleOptions {
        max_drives: 4,
        max_readouts: 2,
        ..ScheduleOptions::default()
    };
    let run = || {
        start.wait();
        let module = context.build(&[], &BuildInputs::new(2.0, 0, &[])).unwrap();
        module.schedule(&options).unwrap();
        module
    };
    let (first, second) = std::thread::scope(|scope| {
        let first = scope.spawn(run);
        let second = scope.spawn(run);
        (first.join().unwrap(), second.join().unwrap())
    });
    drop(context);
    assert_eq!(first.duration_cycles().unwrap(), 0);
    assert_eq!(second.duration_cycles().unwrap(), 0);
    assert_eq!(
        first.print(IrLevel::Pulse).unwrap(),
        second.print(IrLevel::Pulse).unwrap()
    );
}

#[test]
fn loaded_modules_can_intern_attributes_and_serialize_concurrently() {
    let ir = b"module { func.func @shot() { return } }";
    let source = Module::read(ir, &ReadOptions::default()).unwrap();
    let options = LoadOptions {
        schedule: Some("asap"),
        ..LoadOptions::new("shot", 2.0, 0)
    };
    let start = Barrier::new(2);
    let worker = |name: &str| {
        start.wait();
        // The loader shares the source's context with each returned module.
        let module = source.load_function(&options).unwrap();
        for index in 0..32 {
            let marker = format!("{name}-{index}");
            module
                .set_attributes(&format!("{{pulse.thread_probe = {marker:?}}}"))
                .unwrap();
            assert!(!module.serialize().unwrap().is_empty());
            assert!(module.print(IrLevel::Pulse).unwrap().contains(&marker));
        }
    };
    std::thread::scope(|scope| {
        let left = scope.spawn(|| worker("left"));
        let right = scope.spawn(|| worker("right"));
        left.join().unwrap();
        right.join().unwrap();
    });
    assert!(
        !source
            .print(IrLevel::Pulse)
            .unwrap()
            .contains("thread_probe")
    );
}

#[test]
fn native_error_survives_the_temporary_context_and_the_next_call() {
    let inputs = BuildInputs::new(2.0, 0, &[]);
    const DEFINITION_CALL: [i64; 7] = [
        (6 << sys::packed_schema::PAYLOAD_LEN_SHIFT) | sys::packed_schema::OP_CALL_DEFINITION,
        1,
        0,
        0,
        0,
        0,
        b'f' as i64,
    ];
    let Error::Native(error) = Module::from_packed(&DEFINITION_CALL, &inputs).unwrap_err() else {
        panic!("expected a native packed error");
    };
    assert_eq!(error.status, sys::CQP_ERR_PACKED);
    assert_eq!(error.error_code(), Some(ErrorCode::Calibration));
    assert_eq!(error.packed_word, Some(0));
    let message = error.message.as_deref().unwrap();
    assert!(message.contains("definitions by name"));

    let context = Context::acquire().unwrap();
    let invalid = BuildInputs {
        schema_major: u32::MAX,
        ..inputs
    };
    let Error::Native(other) = context.build(&[], &invalid).unwrap_err() else {
        panic!("expected a native ABI error");
    };
    assert_eq!(other.status, sys::CQP_ERR_ABI);
    assert_ne!(other.message.as_deref(), Some(message));
    assert!(message.contains("definitions by name"));
}

#[test]
fn strings_with_nul_return_a_rust_error() {
    let inputs = BuildInputs {
        name: Some("bad\0name"),
        ..BuildInputs::new(2.0, 0, &[])
    };
    assert!(matches!(
        Module::from_packed(&[], &inputs),
        Err(Error::InteriorNul {
            argument: "name",
            position: 3
        })
    ));
}
