// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    cell::RefCell,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

use cudaq_pulse::{
    ClassicalFunction, ClassicalType, Error,
    classical::emulation::{Channel, InProcess},
    export::ManifestFunction,
    simulation::ClassicalHandler,
    wire::{Field, FunctionCodec, Schema, Value, native},
};

#[path = "../../../examples/rust/src/native_wire_handler.rs"]
mod native_wire_handler;

struct FixtureDirectory(PathBuf);

impl FixtureDirectory {
    fn new() -> Self {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let path = env::temp_dir().join(format!(
            "cudaq-pulse-native-wire-{}-{}",
            std::process::id(),
            stamp.as_nanos(),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn build(&self) -> PathBuf {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/classical/fixtures/native_wire_handler.c");
        let output = self
            .0
            .join(format!("parity.{}", env::consts::DLL_EXTENSION));
        let shared = if cfg!(target_os = "macos") {
            "-dynamiclib"
        } else {
            "-shared"
        };
        let result = Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args(["-std=c11", shared, "-fPIC"])
            .arg(source)
            .arg("-o")
            .arg(&output)
            .output()
            .expect("compile the native classical wire fixture");
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        output
    }
}

impl Drop for FixtureDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn native_wire_handlers_match_python() -> Result<(), Box<dyn std::error::Error>> {
    let directory = FixtureDirectory::new();
    let library = directory.build();
    // SAFETY: This test compiled the bounded C fixture used in the guide.
    let documented_answer = unsafe { native_wire_handler::native_parity(&library, [1, 1, 0, 1])? };
    assert_eq!(documented_answer, [Value::U8(vec![1])]);

    let mut function = ClassicalFunction::new("parity", 0.0);
    function.args = vec![ClassicalType::Bits(4)];
    function.results = vec![ClassicalType::Bits(1)];

    // SAFETY: This test compiled the fixture, whose function has the declared
    // C ABI and respects the slot bounds and lifetimes.
    let mut parity = unsafe { native(&library, "parity", &function, None)? };
    for (bits, result) in [
        ([0, 0, 0, 0], 0),
        ([1, 0, 0, 0], 1),
        ([1, 1, 0, 1], 1),
        ([1, 1, 1, 1], 0),
    ] {
        assert_eq!(
            parity.call(&[Value::U8(bits.to_vec())])?,
            [Value::U8(vec![result])]
        );
    }

    // SAFETY: wire_sequence is from the same fixture and writes at most one
    // result byte even when it reports a malformed response length.
    let mut sequence = unsafe { native(&library, "wire_sequence", &function, Some(25))? };
    let mut call = |bits: [u8; 4]| sequence.call(&[Value::U8(bits.to_vec())]);
    let failure = call([0, 0, 0, 0]).unwrap_err();
    assert!(matches!(&failure, Error::ClassicalHostFailure {
        request_id: 0, status: -3, function
    } if function == "parity"));
    assert!(
        failure
            .to_string()
            .contains("request 0 was answered with status -3")
    );
    assert!(matches!(
        call([1, 0, 0, 0]),
        Err(Error::ClassicalResponseMismatch {
            request_id: 1,
            response_id: 2,
            ..
        })
    ));
    assert_eq!(call([0, 0, 1, 0])?, [Value::U8(vec![1])]);
    assert!(call([0, 1, 0, 0]).is_err());
    assert!(call([1, 1, 0, 0]).is_err());
    assert_eq!(call([0, 0, 1, 0])?, [Value::U8(vec![0])]);

    // SAFETY: The provided library and symbol are the trusted fixture. The
    // constructor rejects these sizes and the missing symbol before a call.
    unsafe {
        assert!(matches!(
            native(&library, "parity", &function, Some(24)),
            Err(Error::InvalidWireInput(_))
        ));
        let mut wide_result = function.clone();
        wide_result.results = vec![ClassicalType::I64];
        assert!(matches!(
            native(&library, "parity", &wide_result, Some(25)),
            Err(Error::InvalidWireInput(_))
        ));
        assert!(matches!(
            native(&library, "unexported_function", &function, None),
            Err(Error::ClassicalExecution(_))
        ));
    }

    let parity = RefCell::new(parity);
    let call = |args: &[Value]| parity.borrow_mut().call(args);
    let mut in_process = InProcess::new(&[ClassicalHandler {
        function: &function.name,
        handle: &call,
    }])?;
    let dispatch_key = function.dispatch_key()?;
    let manifest = ManifestFunction {
        name: function.name.clone(),
        dispatch_key,
        random: None,
        link: 0,
        link_name: None,
        argument_types: vec!["bits:4".into()],
        result_types: vec!["bits:1".into()],
        latency_ns: None,
        request_bytes: 25,
        answer_bytes: 25,
        slot_bytes: 25,
        slots: 1,
    };
    let schema = Schema::for_function(&function)?;
    let codec = FunctionCodec::new(&function)?;
    let request = codec.encode_request(&[Field::U8(&[1, 0, 1, 1])], 87, 16, None)?;
    let reply = in_process.call(&manifest, &schema, &request, &[])?;
    let (header, decoded) = codec.decode_answer(&reply.bytes)?;
    assert_eq!((header.request_id, header.timestamp), (87, 16));
    assert_eq!(decoded, Some(vec![Value::U8(vec![1])]));
    Ok(())
}
