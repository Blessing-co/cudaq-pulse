// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use std::{cell::Cell, collections::BTreeMap};

use cudaq_pulse::backends::{Backend, BackendError, FlatProgram};
use cudaq_pulse::system::QuantumSystem;
use cudaq_pulse::{Argument, CompileOptions, ErrorCode, ErrorKind, Param, Target, compile, kernel};
use serde_json::{Value, json};

const ORACLE: &str = include_str!("../../../tests/parity/fixtures/backend_instruction_counts.json");

fn target(control_system: Value) -> Target {
    QuantumSystem::from_dict(&json!({
        "name": "backend_instruction_counts",
        "model": {"kind": "transmon"},
        "clock_ghz": 2.0,
        "qudits": [{
            "index": 0, "frequency_hz": 5.0e9, "anharmonicity_hz": -2.0e8,
            "t1_us": 0.0, "t2_star_us": 0.0,
        }],
        "control_system": control_system,
    }))
    .unwrap()
    .target()
    .unwrap()
}

struct Station {
    instructions: u64,
    line: Option<i64>,
    asked: Cell<usize>,
}

impl Backend for Station {
    type Artifact = ();
    type Output = ();

    fn name(&self) -> &str {
        "station"
    }

    fn control_system(&self) -> Value {
        json!({"controllers": [{"drive_lines": [0], "max_line_instructions": {"drive": 7}}]})
    }

    fn emit(&self, _: &FlatProgram) -> Result<(), BackendError> {
        panic!("counting instructions should not emit")
    }

    fn run(&self, _: &(), _: usize) -> Result<(), BackendError> {
        panic!("counting instructions should not run the instrument")
    }

    fn count_instructions(
        &self,
        program: &FlatProgram,
    ) -> Result<Option<BTreeMap<i64, u64>>, BackendError> {
        self.asked.set(self.asked.get() + 1);
        assert_eq!(program.events.len(), 1);
        assert_eq!(program.events[0].kind, "drive");
        assert_eq!(program.lines.len(), 1);
        let line = self.line.unwrap_or(program.lines[0].line);
        Ok(Some(BTreeMap::from([(line, self.instructions)])))
    }
}

#[kernel]
fn one_pulse() {
    let mut output = drive_line(&qudit(0)?)?;
    drive(&mut output, square(20, 0.2)?)?;
}

#[test]
fn backend_native_instruction_count_checks_match_python() {
    let mut backend = Station {
        instructions: 7,
        line: None,
        asked: Cell::default(),
    };
    let target = target(backend.control_system());
    let kernel = one_pulse(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    compiled
        .lower_placed_with_backend(&[], &[], 0, &backend)
        .unwrap();
    assert_eq!(backend.asked.get(), 1);

    backend.instructions = 8;
    let error = compiled
        .lower_placed_with_backend(&[], &[], 0, &backend)
        .unwrap_err();
    let expected: Value = serde_json::from_str(ORACLE).unwrap();
    assert_eq!(expected["kind"], "ControllerLimitError");
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert_eq!(
        error.error_code().map(ErrorCode::as_str),
        expected["code"].as_str()
    );
    assert_eq!(error.to_string(), expected["diagnostic"]);
    assert_eq!(backend.asked.get(), 2);
    compiled.lower(&[]).unwrap();
    assert_eq!(backend.asked.get(), 2);

    backend.line = Some(9);
    let error = compiled
        .lower_placed_with_backend(&[], &[], 0, &backend)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidValue);
    assert_eq!(error.to_string(), expected["invalid_line"]);
}

#[test]
fn native_controller_limits_apply_before_backend_counting() {
    #[kernel]
    fn runtime_amplitude() {
        let mut output = drive_line(&qudit(0)?)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        drive(&mut output, square(20, amplitude.expr())?)?;
    }

    let backend = Station {
        instructions: 7,
        line: None,
        asked: Cell::default(),
    };
    let mut control = backend.control_system();
    control["controllers"][0]["min_pulse_cycles"] = json!(24);
    let target = target(control);
    let kernel = runtime_amplitude(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let error = compiled
        .lower_placed_with_backend(&[Argument::Float(0.2)], &[], 0, &backend)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);
    assert!(
        error.to_string().contains("plays none shorter than 24"),
        "{error}"
    );
    assert_eq!(backend.asked.get(), 0);
}
