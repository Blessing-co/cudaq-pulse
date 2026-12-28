// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, Kernel, Target, compile, export::ExportOptions,
};
use serde::Deserialize;

type RecordKernel = for<'a> fn(&'a Target) -> BuildResult<Kernel<'a>>;

include!(env!("CUDAQ_PULSE_NIGHTLY_KERNEL_SOURCE"));

#[derive(Deserialize)]
struct Case {
    name: String,
    packed_words: Vec<i64>,
    #[serde(default)]
    arguments: Vec<f64>,
    flat: String,
}

#[derive(Deserialize)]
struct Corpus {
    seed: u64,
    quantum_system: String,
    target: serde_json::Value,
    cases: Vec<Case>,
}

#[test]
fn seeded_kernel_language_and_flat_exports_match_python() -> Result<(), Box<dyn std::error::Error>>
{
    let corpus: Corpus =
        serde_json::from_str(include_str!(env!("CUDAQ_PULSE_NIGHTLY_KERNEL_CASES")))?;
    let target = Target::from_json(corpus.target.to_string())?;
    let options = ExportOptions::new(&corpus.quantum_system, &target);
    assert!(!corpus.cases.is_empty());
    assert_eq!(corpus.cases.len(), RECORDERS.len());
    for (case, record) in corpus.cases.iter().zip(RECORDERS) {
        let context = format!("seed {}, kernel {}", corpus.seed, case.name);
        let kernel = record(&target).unwrap_or_else(|error| panic!("{context}: {error}"));
        assert_eq!(
            kernel.packed_words(),
            case.packed_words,
            "{context}: packed words"
        );
        let arguments: Vec<_> = case
            .arguments
            .iter()
            .copied()
            .map(Argument::Float)
            .collect();
        let scheduled = compile(&kernel, &CompileOptions::default())
            .and_then(|compiled| compiled.lower(&arguments))
            .unwrap_or_else(|error| panic!("{context}: {error}"));
        let flat = scheduled
            .export_v1(&options, None)
            .unwrap_or_else(|error| panic!("{context}: {error}"));
        assert_eq!(String::from_utf8(flat)?, case.flat, "{context}: format /1");
    }
    Ok(())
}
