// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, Context, IrLevel, compile, kernel, system::QuantumSystem,
};
use serde_json::Value;

#[kernel]
fn program(coupled: bool, with_expectation: bool) -> BuildResult<()> {
    let first = qudit(0)?;
    let second = qudit(1)?;
    let mut line = drive_line(&first)?;
    drive(&mut line, square(40, 0.05)?)?;
    if coupled {
        let mut pair = coupling_line(&[first, second])?;
        drive_coupling(&mut pair, square(40, 0.025)?)?;
    }
    if with_expectation {
        expectation(&[first], "pauli_z")?;
    }
    Ok(())
}

#[test]
fn private_compiles_match_shared_and_outlive_the_context() -> Result<(), Box<dyn std::error::Error>>
{
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/coupling_line_configuration.json"
    ))?;
    let target = QuantumSystem::from_dict(&fixture["cases"]["declared"]["system"])?.target()?;
    let options = CompileOptions::default();
    let context = Context::private()?;
    let mut compiled = Vec::new();
    for (coupled, with_expectation) in [(false, false), (true, false), (false, true), (true, true)]
    {
        let kernel = program(&target, coupled, with_expectation)?;
        let private = context.compile(&kernel, &options)?;
        compiled.push((kernel, private));
    }
    drop(context);

    for (kernel, private) in compiled {
        let shared = compile(&kernel, &options)?;
        assert_eq!(private.mlir()?, shared.mlir()?);
        assert_eq!(
            private.lower(&[])?.mlir(IrLevel::Pulse)?,
            shared.lower(&[])?.mlir(IrLevel::Pulse)?,
        );
    }
    Ok(())
}
