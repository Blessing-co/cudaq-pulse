// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A device-backed cuDensityMat runtime and GPU propagation for Pulse modules.

use std::{
    env,
    ffi::{CStr, CString, OsStr, c_void},
    fmt,
    marker::PhantomData,
    mem,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    ptr::{self, NonNull},
};

use cudaq_pulse_sys as sys;

use crate::{
    Error, check_abi,
    formatting::{PythonOption, PythonString},
    module::{Buffer, check_status},
    simulation::{Complex64, CpuProgramOptions, DensityResult, with_program_options},
};

/// Why a usable GPU runtime could not be obtained.
#[derive(Debug)]
#[non_exhaustive]
#[doc = include_str!("python_links/gpu/GpuRuntimeError.md")]
pub enum GpuRuntimeError {
    #[doc = include_str!("python_links/gpu/GpuRuntimeError/SupportNotBuilt.md")]
    SupportNotBuilt(Error),
    /// The runtime or one of its dependencies could not be loaded, or the cuDensityMat ABI differed.
    #[doc = include_str!("python_links/gpu/GpuRuntimeError/Load.md")]
    Load(Error),
    /// The runtime reported no usable NVIDIA device.
    #[doc = include_str!("python_links/gpu/GpuRuntimeError/DeviceUnavailable.md")]
    DeviceUnavailable(Error),
    /// Another error returned by the native GPU runtime interface.
    Native(Error),
}

impl fmt::Display for GpuRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SupportNotBuilt(_) => f.write_str(concat!(
                "This cudaq-pulse build does not include GPU support, so it cannot ",
                "run GPU simulations; CPU simulation (backend=\"cpu\") works without ",
                "it. For GPU simulation, install a Linux wheel ",
                "with GPU support via `pip install \"cudaq-pulse[cu12]\"` or ",
                "`pip install \"cudaq-pulse[cu13]\"`, or rebuild from source with ",
                "-DCUDAQ_PULSE_ENABLE_GPU=ON.",
            )),
            Self::DeviceUnavailable(Error::Native(crate::NativeError {
                message: Some(message),
                ..
            })) => f.write_str(message),
            Self::Load(error) | Self::DeviceUnavailable(error) | Self::Native(error) => {
                error.fmt(f)
            }
        }
    }
}

impl std::error::Error for GpuRuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.cause())
    }
}

impl GpuRuntimeError {
    /// Diagnostic code for an unexpected native failure.
    ///
    /// Availability and loader errors carry their category in the variant.
    /// Their native cause is available through `std::error::Error::source`.
    pub fn error_code(&self) -> Option<crate::ErrorCode> {
        match self {
            Self::Native(error) => error.error_code(),
            Self::SupportNotBuilt(_) | Self::Load(_) | Self::DeviceUnavailable(_) => None,
        }
    }

    /// Source location attached to the underlying GPU diagnostic, when available.
    #[doc = include_str!("python_links/gpu/GpuRuntimeError/location.md")]
    pub const fn location(&self) -> Option<&'static std::panic::Location<'static>> {
        self.cause().location()
    }

    /// Structured problems reported by the underlying GPU availability check.
    #[doc = include_str!("python_links/gpu/GpuRuntimeError/problems.md")]
    pub fn problems(&self) -> impl Iterator<Item = crate::system::Problem> + '_ {
        self.cause().problems()
    }

    const fn cause(&self) -> &Error {
        match self {
            Self::SupportNotBuilt(error)
            | Self::Load(error)
            | Self::DeviceUnavailable(error)
            | Self::Native(error) => error,
        }
    }
}

/// Optional runtime and its dynamically loaded dependencies.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuRuntimeOptions<'a> {
    /// Override the runtime selected by the build and environment.
    pub library: Option<&'a Path>,
    /// Libraries to load before the CUDA-Q Pulse runtime, in dependency order.
    pub dependencies: &'a [&'a Path],
    /// Expected cuDensityMat ABI version, encoded as major × 10000 + minor × 100.
    pub expected_cudensitymat_abi: Option<i64>,
}

/// An owned runtime that reported at least one usable device.
#[doc = include_str!("python_links/gpu/GpuRuntime.md")]
pub struct GpuRuntime {
    raw: RuntimeHandle,
    path: PathBuf,
    device_count: i32,
    cudensitymat_version: i64,
    cuda_major: Option<i32>,
}

/// A borrowed view of the already loaded GPU runtime library.
#[derive(Clone, Copy, Debug)]
pub struct GpuRuntimeLibrary<'runtime> {
    runtime: &'runtime GpuRuntime,
}

/// The address of a function or data symbol in the loaded GPU runtime.
#[derive(Debug)]
pub struct GpuRuntimeSymbol<'runtime> {
    address: NonNull<c_void>,
    runtime: PhantomData<&'runtime GpuRuntime>,
}

impl<'runtime> GpuRuntimeLibrary<'runtime> {
    /// Resolve a symbol in this runtime library's loader scope. Libraries
    /// preloaded separately through [GpuRuntimeOptions::dependencies] have
    /// their own lookup scopes. A forked child receives an execution error.
    pub fn symbol(self, name: &CStr) -> Result<GpuRuntimeSymbol<'runtime>, Error> {
        let mut address = ptr::null_mut();
        // SAFETY: The runtime is borrowed, name is NUL-terminated, and address
        // is writable. The symbol remains borrowed from the runtime.
        let status = unsafe {
            sys::cqp_gpu_runtime_lookup_symbol(
                self.runtime.raw.0.as_ptr(),
                name.as_ptr(),
                &mut address,
            )
        };
        check_status(status)?;
        let address = NonNull::new(address).ok_or(Error::InvalidNativeOutput {
            operation: "resolve GPU runtime symbol",
            reason: "missing symbol address",
        })?;
        Ok(GpuRuntimeSymbol {
            address,
            runtime: PhantomData,
        })
    }
}

impl GpuRuntimeSymbol<'_> {
    /// Return the raw address. Keep the owning [GpuRuntime] alive for every
    /// use of this pointer and use it in the process that loaded the runtime.
    /// Accessing data or calling a function through it is unsafe and requires
    /// the symbol's exact type and, for a function, its calling convention and
    /// argument preconditions.
    pub const fn as_ptr(&self) -> *mut c_void {
        self.address.as_ptr()
    }
}

struct RuntimeHandle(NonNull<sys::cqp_gpu_runtime_s>);

impl Drop for RuntimeHandle {
    fn drop(&mut self) {
        // SAFETY: This object exclusively owns the handle.
        unsafe { sys::cqp_gpu_runtime_free(self.0.as_ptr()) }
    }
}

impl fmt::Display for GpuRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GpuRuntime(path=PosixPath({}), device_count={}, cuda_major={})",
            PythonString(&self.path.to_string_lossy()),
            self.device_count,
            PythonOption(self.cuda_major),
        )
    }
}

impl fmt::Debug for GpuRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

// SAFETY: The native runtime handle owns immutable library references. Each
// call uses its own JIT module and the cuDensityMat runtime's thread-local state.
unsafe impl Send for GpuRuntime {}
// SAFETY: Shared use does not change the handle's library references.
unsafe impl Sync for GpuRuntime {}

fn path_string(path: &Path) -> Result<CString, GpuRuntimeError> {
    CString::new(path.as_os_str().as_bytes()).map_err(|error| {
        GpuRuntimeError::Load(Error::InteriorNul {
            argument: "GPU library path",
            position: error.nul_position(),
        })
    })
}

/// Return an owned GPU runtime after checking that a usable device is available.
///
/// ```no_run
/// use cudaq_pulse::runtime::require_gpu_runtime;
///
/// # fn main() -> Result<(), cudaq_pulse::gpu::GpuRuntimeError> {
/// let runtime = require_gpu_runtime()?;
/// println!("{runtime}");
/// # Ok(())
/// # }
/// ```
#[doc = include_str!("python_links/gpu/require_gpu_runtime.md")]
pub fn require_gpu_runtime() -> Result<GpuRuntime, GpuRuntimeError> {
    GpuRuntime::load()
}

impl GpuRuntime {
    /// Load the built runtime or the one identified by CUDM_RUNTIME_LIB.
    pub fn load() -> Result<Self, GpuRuntimeError> {
        Self::load_with(&GpuRuntimeOptions::default())
    }

    /// Load the configured runtime and check its ABI and device availability.
    pub fn load_with(options: &GpuRuntimeOptions<'_>) -> Result<Self, GpuRuntimeError> {
        check_abi().map_err(GpuRuntimeError::Native)?;
        let library = options.library.map(path_string).transpose()?;
        let runtime_override = if options
            .library
            .is_none_or(|path| path.as_os_str().is_empty())
            && options.dependencies.is_empty()
        {
            env::var("CUDM_RUNTIME_LIB").ok()
        } else {
            None
        };
        let dependencies = options
            .dependencies
            .iter()
            .map(|path| path_string(path))
            .collect::<Result<Vec<_>, _>>()?;
        let names: Vec<_> = dependencies.iter().map(|path| path.as_ptr()).collect();
        let options = sys::cqp_gpu_runtime_options {
            size: mem::size_of::<sys::cqp_gpu_runtime_options>(),
            version: sys::CQP_GPU_RUNTIME_OPTIONS_VERSION,
            library: library.as_ref().map_or(ptr::null(), |path| path.as_ptr()),
            dependencies: names.as_ptr(),
            dependency_count: names.len(),
            expected_cudensitymat_abi: options.expected_cudensitymat_abi.unwrap_or(0),
        };
        let mut info = sys::cqp_gpu_runtime_info {
            size: mem::size_of::<sys::cqp_gpu_runtime_info>(),
            problem: sys::CQP_GPU_RUNTIME_OK,
            device_count: 0,
            cudensitymat_version: 0,
            path: ptr::null(),
            cuda_major: 0,
        };
        let mut handle = ptr::null_mut();
        // SAFETY: The options, dependency list and strings remain live, and
        // both outputs point to writable storage for the requested ABI.
        let status = unsafe { sys::cqp_gpu_runtime_load(&options, &mut handle, &mut info) };
        check_status(status).map_err(|error| match info.problem {
            sys::CQP_GPU_SUPPORT_NOT_BUILT => GpuRuntimeError::SupportNotBuilt(error),
            sys::CQP_GPU_RUNTIME_LOAD_FAILED => {
                let error = match (runtime_override, error) {
                    // A path containing a library name alone can resolve through the
                    // platform's loader search path. Keep its loader diagnostic.
                    (Some(path), Error::Native(error))
                        if error.status == sys::CQP_ERR_EXECUTION
                            && Path::new(&path).is_absolute()
                            && !Path::new(&path).is_file() =>
                    {
                        Error::GpuRuntimeOverrideNotFile { path, error }
                    }
                    (_, error) => error,
                };
                GpuRuntimeError::Load(error)
            }
            sys::CQP_GPU_DEVICE_UNAVAILABLE => GpuRuntimeError::DeviceUnavailable(error),
            _ => GpuRuntimeError::Native(error),
        })?;
        let raw = RuntimeHandle(NonNull::new(handle).ok_or(GpuRuntimeError::Native(
            Error::InvalidNativeOutput {
                operation: "load GPU runtime",
                reason: "missing runtime handle",
            },
        ))?);
        if info.device_count <= 0 || info.cudensitymat_version <= 0 {
            return Err(GpuRuntimeError::Native(Error::InvalidNativeOutput {
                operation: "load GPU runtime",
                reason: "invalid version or device count",
            }));
        }
        if info.path.is_null() || info.cuda_major < 0 {
            return Err(GpuRuntimeError::Native(Error::InvalidNativeOutput {
                operation: "load GPU runtime",
                reason: "invalid runtime path or CUDA major",
            }));
        }
        // SAFETY: The native runtime owns this NUL-terminated path until raw
        // is dropped. Copy the bytes to an owned path before returning.
        let path = unsafe { CStr::from_ptr(info.path) };
        Ok(Self {
            raw,
            path: PathBuf::from(OsStr::from_bytes(path.to_bytes())),
            device_count: info.device_count,
            cudensitymat_version: info.cudensitymat_version,
            cuda_major: (info.cuda_major != 0).then_some(info.cuda_major),
        })
    }

    /// Path or library name selected by the native runtime loader.
    #[doc = include_str!("python_links/gpu/GpuRuntime/path.md")]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Borrow the loaded runtime library for symbol lookup.
    #[doc = include_str!("python_links/gpu/GpuRuntime/library.md")]
    pub const fn library(&self) -> GpuRuntimeLibrary<'_> {
        GpuRuntimeLibrary { runtime: self }
    }

    /// Selected CUDA major, when the runtime configuration identifies it.
    #[doc = include_str!("python_links/gpu/GpuRuntime/cuda_major.md")]
    pub fn cuda_major(&self) -> Option<i32> {
        self.cuda_major
    }

    /// Number of NVIDIA devices detected when the runtime was loaded.
    #[doc = include_str!("python_links/gpu/GpuRuntime/device_count.md")]
    pub fn device_count(&self) -> i32 {
        self.device_count
    }

    /// Encoded version of the loaded cuDensityMat library.
    pub fn cudensitymat_version(&self) -> i64 {
        self.cudensitymat_version
    }

    /// The caller keeps the borrowed module alive while the JIT copies it.
    pub(crate) unsafe fn propagate_raw(
        &self,
        module: sys::cqp_module,
        options: &CpuProgramOptions<'_>,
    ) -> Result<DensityResult, Error> {
        let mut dimension = 0;
        let mut result = Buffer(sys::cqp_buffer {
            data: ptr::null(),
            size: 0,
        });
        let status = with_program_options(options, false, &[], &mut |inputs| {
            // SAFETY: The marshaller keeps nested inputs live, both handles
            // are borrowed, and the result slots are writable.
            unsafe {
                sys::cqp_module_simulate_gpu(
                    self.raw.0.as_ptr(),
                    module,
                    inputs,
                    &mut result.0,
                    &mut dimension,
                )
            }
        });
        check_status(status)?;
        let bytes = result.bytes()?;
        if dimension == 0
            || dimension
                .checked_mul(dimension)
                .and_then(|cells| cells.checked_mul(16))
                != Some(bytes.len())
        {
            return Err(Error::InvalidNativeOutput {
                operation: "GPU propagation",
                reason: "invalid density dimensions",
            });
        }
        let (values, _) = bytes.as_chunks::<16>();
        let density = values
            .iter()
            .map(|value| {
                let (parts, _) = value.as_chunks::<8>();
                Complex64::new(f64::from_ne_bytes(parts[0]), f64::from_ne_bytes(parts[1]))
            })
            .collect();
        Ok(DensityResult { dimension, density })
    }
}
