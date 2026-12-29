// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use std::error::Error as _;

use cudaq_pulse::{
    BuildResult, CompileOptions, ErrorCode, ErrorKind, NativeError, Target, compile, kernel,
};
use serde_json::Value;

const TARGET: &str = include_str!("../../../tests/parity/targets/transmon_surface17.json");
const ORACLE: &str = include_str!("../../../tests/parity/fixtures/frontend_diagnostics.json");

#[test]
fn record_and_compile_error_locations_match_python() -> BuildResult<()> {
    let assertion_line = line!() + 3;
    #[kernel]
    fn asserted_probe(rounds: i64) {
        assert!(rounds > 0, "need a positive round count");
        let mut line = drive_line(&qudit(0)?)?;
        drive(&mut line, square(40, 0.1)?)?;
    }

    let waveform_line = line!() + 4;
    #[kernel]
    fn gaussian_probe(sigma: f64) {
        let mut line = drive_line(&qudit(0)?)?;
        drive(&mut line, gaussian(40, 0.1, sigma)?)?;
    }

    let target = Target::from_json(TARGET).unwrap();
    let options = CompileOptions::default();
    let asserted = asserted_probe(&target, 0)
        .err()
        .expect("host assertion must reject zero rounds");
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["record_assertion_location"];
    assert_eq!(
        asserted.error_code().map(ErrorCode::as_str),
        expected["code"].as_str()
    );
    assert_eq!(asserted.to_string(), expected["message"]);
    let location = asserted
        .location()
        .expect("kernel assertion has a location");
    assert_eq!(
        (location.file(), location.line()),
        (file!(), assertion_line)
    );

    let accepted = gaussian_probe(&target, 10.0)?;
    compile(&accepted, &options).unwrap();
    let rejected = gaussian_probe(&target, 0.0)?;
    let error = compile(&rejected, &options).expect_err("zero Gaussian sigma must fail");
    let expected = &oracle["compile_waveform_location"];
    assert_eq!(expected["kind"], "CompilationError");
    assert_eq!(error.kind(), ErrorKind::Compilation);
    assert_eq!(
        error.error_code().map(ErrorCode::as_str),
        expected["code"].as_str()
    );
    assert!(
        error
            .to_string()
            .contains(expected["message"].as_str().unwrap())
    );
    let location = error
        .location()
        .expect("native packed diagnostic has a location");
    assert_eq!((location.file(), location.line()), (file!(), waveform_line));
    let native = error
        .source()
        .and_then(std::error::Error::source)
        .and_then(|error| error.downcast_ref::<NativeError>())
        .unwrap();
    assert_eq!(native.error_code(), Some(ErrorCode::WrongArgument));
    Ok(())
}
