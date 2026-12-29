// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    ffi::{CStr, CString, c_void},
    fmt, mem,
    os::unix::ffi::OsStrExt,
    path::Path,
    ptr::NonNull,
    slice,
};

use super::{FunctionCodec, HEADER_BYTES, Part, Value};
use crate::{ClassicalFunction, Error, formatting::PythonString, module::c_string};

const DEFAULT_SLOT_BYTES: usize = 1024;

type Handler = unsafe extern "C" fn(*const c_void, *mut c_void, usize);

struct Library(NonNull<c_void>);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: This is the owned reference from a successful dlopen.
        unsafe { libc::dlclose(self.0.as_ptr()) };
    }
}

fn loader_error() -> String {
    // SAFETY: POSIX returns either null or a NUL-terminated diagnostic valid
    // until the next loader error on this thread. Copy it immediately.
    unsafe {
        let diagnostic = libc::dlerror();
        if diagnostic.is_null() {
            "the platform loader supplied no diagnostic".into()
        } else {
            CStr::from_ptr(diagnostic).to_string_lossy().into_owned()
        }
    }
}

struct Slot {
    storage: Vec<u64>,
    bytes: usize,
}

impl Slot {
    fn new(bytes: usize) -> Result<Self, Error> {
        let words = bytes.div_ceil(mem::size_of::<u64>());
        let mut storage = Vec::new();
        storage.try_reserve_exact(words).map_err(|error| {
            Error::ClassicalExecution(format!("cannot allocate a native wire slot: {error}"))
        })?;
        storage.resize(words, 0);
        Ok(Self { storage, bytes })
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: The initialized word allocation covers the requested slot.
        // This borrow is exclusive, and u8 accepts every bit pattern.
        unsafe { slice::from_raw_parts_mut(self.storage.as_mut_ptr().cast(), self.bytes) }
    }
}

/// A named C host handler with private reusable request and response slots.
///
/// Calls on this instance run in sequence. For an existing Rust simulation
/// or emulation callback, capture it in a `RefCell` and call it with the
/// callback's wire values.
pub struct NativeHandler {
    handler: Handler,
    _library: Library,
    function: String,
    codec: FunctionCodec,
    request: Slot,
    response: Slot,
    next_id: u32,
}

impl fmt::Debug for NativeHandler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeHandler")
            .field("function", &self.function)
            .field("slot_bytes", &self.request.bytes)
            .finish_non_exhaustive()
    }
}

/// Load a C host handler for a resolved classical function.
///
/// `None` uses a 1024-byte slot. An explicit size must fit both encoded
/// packets, including their headers. The loaded library stays live until
/// the handler is dropped.
///
/// # Safety
///
/// The caller must trust the library's code, including initializers,
/// finalizers, and effects of loading and unloading it in this process.
/// The symbol must be a callable C function with the signature
/// `void handler(const void *request, void *response, size_t slot_bytes)`
/// and must return without unwinding across the C boundary. Each slot starts at an
/// 8-byte-aligned address and contains exactly `slot_bytes` available bytes.
/// Read only the request and write only the response, within those bounds.
/// Both pointers and any data borrowed from them expire when the handler returns.
/// The wire payload is tightly packed and can contain unaligned fields.
#[doc = include_str!("../python_links/wire/native.md")]
pub unsafe fn native(
    library: impl AsRef<Path>,
    symbol: &str,
    function: &ClassicalFunction,
    slot_bytes: Option<usize>,
) -> Result<NativeHandler, Error> {
    let bytes = slot_bytes.unwrap_or(DEFAULT_SLOT_BYTES);
    let codec = FunctionCodec::new(function)?;
    if [Part::Arguments, Part::Results].into_iter().any(|part| {
        codec
            .schema
            .fields(part)
            .iter()
            .try_fold(HEADER_BYTES, |total, field| {
                total.checked_add(field.size_bytes as usize)
            })
            .is_none_or(|needed| needed > bytes)
    }) {
        return Err(Error::InvalidWireInput(
            "native handler slot is too small for the declared request and response",
        ));
    }

    let library = library.as_ref();
    let path =
        CString::new(library.as_os_str().as_bytes()).map_err(|error| Error::InteriorNul {
            argument: "native wire library path",
            position: error.nul_position(),
        })?;
    let name = c_string(symbol, "native wire handler symbol")?;
    let request = Slot::new(bytes)?;
    let response = Slot::new(bytes)?;
    // SAFETY: path is a live C string. The caller accepts the library's
    // load-time effects and the library stays local to the process loader.
    let handle =
        NonNull::new(unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) })
            .ok_or_else(|| {
                Error::ClassicalExecution(format!(
                    "cannot load native wire library {}: {}",
                    PythonString(&library.to_string_lossy()),
                    loader_error(),
                ))
            })?;
    let library = Library(handle);
    // SAFETY: The owned library is live, the symbol name is NUL-terminated,
    // and the previous error is cleared before resolving the symbol.
    let entry = unsafe {
        libc::dlerror();
        libc::dlsym(library.0.as_ptr(), name.as_ptr())
    };
    let entry = NonNull::new(entry).ok_or_else(|| {
        Error::ClassicalExecution(format!(
            "cannot find native wire handler {}: {}",
            PythonString(symbol),
            loader_error(),
        ))
    })?;
    // SAFETY: POSIX dlsym supports casting function addresses to function
    // pointers. The caller guarantees this symbol has Handler's C signature.
    let handler = unsafe { mem::transmute::<*mut c_void, Handler>(entry.as_ptr()) };

    Ok(NativeHandler {
        handler,
        _library: library,
        function: function.name.clone(),
        codec,
        request,
        response,
        next_id: 0,
    })
}

impl NativeHandler {
    /// Call the host with typed arguments and decode its correlated response.
    pub fn call(&mut self, args: &[Value]) -> Result<Vec<Value>, Error> {
        let fields = args.iter().map(Value::as_field).collect::<Vec<_>>();
        let request_id = self.next_id;
        let encoded = self.codec.encode_request(&fields, request_id, 0, None)?;
        let request = self.request.bytes_mut();
        let response = self.response.bytes_mut();
        request.fill(0);
        response.fill(0);
        request
            .get_mut(..encoded.len())
            .ok_or(Error::InvalidWireInput(
                "native handler request exceeds its slot",
            ))?
            .copy_from_slice(&encoded);
        // SAFETY: Both aligned slots are separately allocated and valid for
        // the configured size. The owned library is live, and the caller of
        // native guaranteed the symbol respects the pointer contract.
        unsafe {
            (self.handler)(
                request.as_ptr().cast(),
                response.as_mut_ptr().cast(),
                request.len(),
            )
        };
        let (answer, values) = self.codec.decode_answer(response)?;
        if answer.request_id != request_id {
            return Err(Error::ClassicalResponseMismatch {
                function: self.function.clone(),
                request_id,
                response_id: answer.request_id,
            });
        }
        self.next_id = request_id.wrapping_add(1);
        if answer.status != 0 {
            return Err(Error::ClassicalHostFailure {
                function: self.function.clone(),
                request_id,
                status: answer.status,
            });
        }
        Ok(values.unwrap_or_default())
    }
}
