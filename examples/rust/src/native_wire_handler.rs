// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// [docs:native_handler]
use std::path::Path;

use cudaq_pulse::{
    ClassicalFunction, ClassicalType, Error,
    wire::{self, Value},
};

/// Call the fixture's native four-bit parity handler.
///
/// # Safety
///
/// The caller must trust the native library and ensure that its `parity`
/// symbol follows the host-call ABI and the wire slot bounds and lifetimes.
pub unsafe fn native_parity(library: &Path, bits: [u8; 4]) -> Result<Vec<Value>, Error> {
    let mut function = ClassicalFunction::new("parity__4", 0.0);
    function.args = vec![ClassicalType::Bits(4)];
    function.results = vec![ClassicalType::Bits(1)];

    // SAFETY: The caller supplies the library and the guarantees above.
    let mut handler = unsafe { wire::native(library, "parity", &function, None)? };
    handler.call(&[Value::U8(bits.to_vec())])
}
// [/docs:native_handler]
