// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    env,
    ffi::CString,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use cudaq_pulse::{
    Error, ErrorKind,
    gpu::{GpuRuntime, GpuRuntimeError, GpuRuntimeOptions},
};

#[path = "fixtures/gpu_runtime.rs"]
mod mock;

use mock::FixtureDirectory;

fn diagnostic_fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap()
}

#[test]
fn gpu_runtime_library_looks_up_only_the_runtime_scope() {
    let fixture = FixtureDirectory::new();
    let runtime_path = fixture.build_runtime(1, 0);
    let dependency = fixture.build_library("dependency", &["-DMOCK_GPU_DEPENDENCY"]);
    let runtime = GpuRuntime::load_with(&GpuRuntimeOptions {
        library: Some(&runtime_path),
        dependencies: &[&dependency],
        ..GpuRuntimeOptions::default()
    })
    .unwrap();
    let oracle = diagnostic_fixture();
    let expected = &oracle["gpu_runtime_library"];
    let symbol = |key: &str| CString::new(expected[key].as_str().unwrap()).unwrap();
    let library = runtime.library();
    let value = library.symbol(&symbol("symbol")).unwrap();
    // SAFETY: This address names the mock's C function returning int with no
    // parameters. The borrowed symbol and its owning runtime remain alive.
    let value_fn = unsafe {
        std::mem::transmute::<*mut std::ffi::c_void, unsafe extern "C" fn() -> std::ffi::c_int>(
            value.as_ptr(),
        )
    };
    // SAFETY: The mock function takes no arguments and has no preconditions.
    let observed = unsafe { value_fn() };
    assert_eq!(i64::from(observed), expected["value"].as_i64().unwrap());
    for name in ["dependency_symbol", "missing"] {
        let error = library.symbol(&symbol(name)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotFound, "{error}");
    }
    assert_eq!(
        library.symbol(c"").unwrap_err().kind(),
        ErrorKind::InvalidValue
    );
}

fn assert_gpu_metadata(error: &GpuRuntimeError, expected: &serde_json::Value) {
    assert!(std::error::Error::source(error).is_some_and(|cause| cause.is::<Error>()));
    assert!(error.error_code().is_none() && expected["code"].is_null());
    assert!(error.location().is_none() && expected["location"].is_null());
    let problems: Vec<_> = error
        .problems()
        .map(|problem| serde_json::json!({"message": problem.message, "fix": problem.fix}))
        .collect();
    assert_eq!(serde_json::json!(problems), expected["problems"]);
}

#[test]
fn missing_gpu_support_displays_like_python() {
    const CLEAN_ENV: &str = "CUDAQ_PULSE_GPU_SUPPORT_TEST_CLEAN_ENV";
    if env::var_os(CLEAN_ENV).is_none() {
        let output = Command::new(env::current_exe().unwrap())
            .args(["--exact", "missing_gpu_support_displays_like_python"])
            .env(CLEAN_ENV, "1")
            .env_remove("CUDM_RUNTIME_LIB")
            .env_remove("CUDAQ_PULSE_CUDA")
            .output()
            .unwrap();
        assert!(output.status.success(), "{:?}", output);
        return;
    }

    let error = match cudaq_pulse::runtime::require_gpu_runtime() {
        Err(error @ GpuRuntimeError::SupportNotBuilt(_)) => error,
        #[cfg(target_os = "macos")]
        other => panic!("expected a compiler-only runtime: {other:?}"),
        #[cfg(not(target_os = "macos"))]
        _ => return,
    };
    let oracle = diagnostic_fixture();
    let expected = &oracle["gpu_support_not_built"];
    assert_eq!(error.to_string(), expected["exact_message"]);
    assert_gpu_metadata(&error, expected);
}

#[test]
fn invalid_runtime_override_diagnostics_match_python() {
    const INHERITED_PATH: &str = "CUDAQ_PULSE_GPU_OVERRIDE_TEST_PATH";
    let oracle = diagnostic_fixture();
    let cases = oracle["gpu_runtime_invalid_overrides"].as_array().unwrap();
    if let Ok(path) = env::var(INHERITED_PATH) {
        let expected = cases.iter().find(|case| case["path"] == path).unwrap();
        let error = cudaq_pulse::runtime::require_gpu_runtime().unwrap_err();
        assert!(matches!(error, GpuRuntimeError::Load(_)));
        assert_eq!(error.to_string(), expected["exact_message"]);
        assert_gpu_metadata(&error, expected);
        return;
    }

    for case in cases {
        let path = case["path"].as_str().unwrap();
        let output = Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "invalid_runtime_override_diagnostics_match_python",
            ])
            .env(INHERITED_PATH, path)
            .env("CUDM_RUNTIME_LIB", path)
            .env_remove("CUDAQ_PULSE_CUDA")
            .output()
            .unwrap();
        assert!(output.status.success(), "{:?}", output);
    }
}

#[test]
fn missing_explicit_gpu_runtime_is_a_load_error() {
    let path = Path::new("/cudaq-pulse/missing/test/runtime.so");
    let error = GpuRuntime::load_with(&GpuRuntimeOptions {
        library: Some(path),
        ..GpuRuntimeOptions::default()
    })
    .unwrap_err();
    assert!(matches!(&error, GpuRuntimeError::Load(_)), "{error}");
}

#[test]
fn neutral_atom_model_uses_cpu_and_refuses_gpu() {
    use cudaq_pulse::{
        Argument, BuildResult, CompileOptions, Error, ErrorKind, Param, SimOptions, Target,
        compile, kernel, simulate,
        simulation::{CpuProgramOptions, SimulationBackend},
    };

    let mut document: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/atom_array.json"
    ))
    .unwrap();
    #[kernel]
    fn target_model() -> BuildResult<()> {
        let atom = qudit(0)?;
        let mut line = drive_line(&atom)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let pulse = square(2, &amplitude)?;
        drive(&mut line, pulse)
    }
    let schedule = |target: &Target| {
        let kernel = target_model(target).unwrap();
        compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[Argument::Float(0.0)])
            .unwrap()
    };
    let neutral = Target::from_json(document.to_string()).unwrap();
    let program = schedule(&neutral);
    let error = program.check_gpu_support().unwrap_err();
    assert_eq!(error, Error::CpuOnlySimulationModel("NeutralAtomModel"));
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..CpuProgramOptions::default()
        },
        backend: SimulationBackend::Cpu,
        ..SimOptions::default()
    };
    let cpu = simulate(&program, &options).unwrap();
    assert_eq!(cpu.density.probability(0), Some(1.0));
    let runtime_directory = FixtureDirectory::new();
    let library = runtime_directory.build_runtime(1, 0);
    let runtime = GpuRuntime::load_with(&GpuRuntimeOptions {
        library: Some(&library),
        ..GpuRuntimeOptions::default()
    })
    .unwrap();
    let error = simulate(
        &program,
        &SimOptions {
            backend: SimulationBackend::Gpu(&runtime),
            ..options
        },
    )
    .unwrap_err();
    assert_eq!(error, Error::CpuOnlySimulationModel("NeutralAtomModel"));
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap();
    let diagnostic = &oracle["simulate_cpu_only_model"];
    assert_eq!(error.to_string(), diagnostic["message"].as_str().unwrap());
    assert_eq!(error.error_code(), None);
    assert_eq!(error.location().is_none(), diagnostic["location"].is_null());
    assert_eq!(
        error.problems().count(),
        diagnostic["problems"].as_array().unwrap().len()
    );

    document.as_object_mut().unwrap().remove("simulation_model");
    let generic = Target::from_json(document.to_string()).unwrap();
    assert!(generic.has_own_carrier());
    assert!(schedule(&generic).check_gpu_support().is_ok());
}

#[test]
fn runtime_abi_and_device_checks_do_not_require_cuda() {
    let fixtures = FixtureDirectory::new();
    let oracle = diagnostic_fixture();
    for case in oracle["gpu_device_unavailable"].as_array().unwrap() {
        assert_eq!(case["kind"], "GpuDeviceUnavailableError");
        let status = i32::try_from(case["status"].as_i64().unwrap()).unwrap();
        let library = fixtures.build_runtime(0, status);
        let no_device = GpuRuntime::load_with(&GpuRuntimeOptions {
            library: Some(&library),
            ..GpuRuntimeOptions::default()
        })
        .unwrap_err();
        assert!(matches!(no_device, GpuRuntimeError::DeviceUnavailable(_)));
        assert_eq!(
            no_device.to_string(),
            case["message_template"]
                .as_str()
                .unwrap()
                .replace("{path}", &library.to_string_lossy()),
        );
        assert_gpu_metadata(&no_device, case);
    }
    let available = fixtures.build_runtime(1, 0);

    let mut options = GpuRuntimeOptions {
        library: Some(&available),
        expected_cudensitymat_abi: Some(400),
        ..GpuRuntimeOptions::default()
    };
    let mismatch = GpuRuntime::load_with(&options).unwrap_err();
    assert!(matches!(mismatch, GpuRuntimeError::Load(_)), "{mismatch}");
    assert!(
        mismatch
            .to_string()
            .contains("does not match the requested ABI")
    );

    options.expected_cudensitymat_abi = Some(300);
    let absent_library = fixtures.0.join("absent-dependency");
    let missing = GpuRuntime::load_with(&GpuRuntimeOptions {
        dependencies: &[&absent_library],
        ..options
    })
    .unwrap_err();
    assert!(matches!(missing, GpuRuntimeError::Load(_)), "{missing}");

    let runtime = GpuRuntime::load_with(&options).unwrap();
    assert_eq!(runtime.path(), available);
    assert_eq!(runtime.device_count(), 1);
    assert_eq!(runtime.cudensitymat_version(), 307);
    check_legacy_info_prefix(&available);
}

fn check_legacy_info_prefix(library: &Path) {
    use cudaq_pulse_sys as sys;
    use std::{ffi::CString, mem, os::unix::ffi::OsStrExt, ptr};

    #[repr(C)]
    struct LegacyInfo {
        size: usize,
        problem: sys::cqp_gpu_runtime_problem,
        devices: i32,
        cudensitymat_version: i64,
    }

    #[repr(C)]
    struct LegacyAllocation {
        info: LegacyInfo,
        after_info: [u64; 2],
    }

    let native_path = CString::new(library.as_os_str().as_bytes()).unwrap();
    let options = sys::cqp_gpu_runtime_options {
        size: mem::size_of::<sys::cqp_gpu_runtime_options>(),
        version: sys::CQP_GPU_RUNTIME_OPTIONS_VERSION,
        library: native_path.as_ptr(),
        dependencies: ptr::null(),
        dependency_count: 0,
        expected_cudensitymat_abi: 0,
    };
    let mut output = LegacyAllocation {
        info: LegacyInfo {
            size: mem::size_of::<LegacyInfo>(),
            problem: sys::CQP_GPU_RUNTIME_OK,
            devices: 0,
            cudensitymat_version: 0,
        },
        after_info: [u64::MAX; 2],
    };
    let mut handle = ptr::null_mut();
    // SAFETY: The explicit library path and output slots are live. The
    // supplied size limits the write to the released prefix.
    let status = unsafe {
        sys::cqp_gpu_runtime_load(&options, &mut handle, ptr::addr_of_mut!(output.info).cast())
    };
    assert_eq!(status, sys::CQP_OK);
    assert!(!handle.is_null());
    // SAFETY: The successful load transferred ownership of the handle.
    unsafe { sys::cqp_gpu_runtime_free(handle) };
    assert_eq!(output.info.size, mem::size_of::<LegacyInfo>());
    assert_eq!(output.info.problem, sys::CQP_GPU_RUNTIME_OK);
    assert_eq!(output.info.devices, 1);
    assert_eq!(output.info.cudensitymat_version, 307);
    assert_eq!(output.after_info, [u64::MAX; 2]);
}

#[test]
fn required_runtime_metadata_matches_python_without_cuda() {
    use cudaq_pulse::{gpu, runtime};

    const EXPLICIT_PATH: &str = "CUDAQ_PULSE_GPU_METADATA_TEST_EXPLICIT_PATH";
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap();
    let reference = &oracle["gpu_runtime_metadata"];
    if let Some(explicit) = env::var_os(EXPLICIT_PATH) {
        let explicit = PathBuf::from(explicit);
        let path = PathBuf::from(env::var_os("CUDM_RUNTIME_LIB").unwrap());
        let major = env::var("CUDAQ_PULSE_CUDA").ok();
        let expected_major = major.as_ref().map(|major| major.parse().unwrap());
        let expected_display = reference["display"]
            .as_str()
            .unwrap()
            .replace("{path}", &path.to_string_lossy())
            .replace("{cuda_major}", major.as_deref().unwrap_or("None"));
        let devices = reference["device_count"].as_i64().unwrap();
        for load in [gpu::require_gpu_runtime, runtime::require_gpu_runtime] {
            let runtime = load().unwrap();
            assert_eq!(runtime.path(), path);
            assert_eq!(runtime.cuda_major(), expected_major);
            assert_eq!(i64::from(runtime.device_count()), devices);
            assert_eq!(runtime.to_string(), expected_display);
            assert_eq!(format!("{runtime:?}"), expected_display);
        }
        let selected = runtime::gpu::GpuRuntime::load_with(&GpuRuntimeOptions {
            library: Some(&explicit),
            ..GpuRuntimeOptions::default()
        })
        .unwrap();
        assert_eq!(selected.path(), explicit);
        assert_eq!(selected.cuda_major(), None);
        return;
    }

    let fixtures = FixtureDirectory::new();
    let explicit = fixtures.build_runtime(1, 0);
    let path = fixtures.0.join(format!(
        "{}.{}",
        reference["filename"].as_str().unwrap(),
        env::consts::DLL_EXTENSION,
    ));
    fs::copy(&explicit, &path).unwrap();
    for major in [None, Some("13")] {
        let mut command = Command::new(env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "required_runtime_metadata_matches_python_without_cuda",
            ])
            .env(EXPLICIT_PATH, &explicit)
            .env("CUDM_RUNTIME_LIB", &path)
            .env_remove("CUDAQ_PULSE_CUDA");
        if let Some(major) = major {
            command.env("CUDAQ_PULSE_CUDA", major);
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
#[ignore = "requires a working NVIDIA GPU and cuDensityMat runtime"]
fn native_gpu_agrees_with_cpu_on_a_scheduled_program() {
    use cudaq_pulse::{
        BuildResult, CompileOptions, NS, Target, compile, kernel, simulation::CpuProgramOptions,
    };

    let gpu = GpuRuntime::load().unwrap();
    assert!(gpu.device_count() > 0 && gpu.cudensitymat_version() > 0);
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    #[kernel]
    fn gpu_rabi() -> BuildResult<()> {
        let q = qudit(0)?;
        let mut line = drive_line(&q)?;
        let wave = square(NS.checked_scale(20.0)?, std::f64::consts::FRAC_PI_2 / 20.0)?;
        drive(&mut line, wave)?;
        wait(&mut line, NS.checked_scale(5.0)?)
    }
    let kernel = gpu_rabi(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let scheduled = compiled.lower(&[]).unwrap();
    let options = CpuProgramOptions {
        modes: &[0],
        level_counts: &[2; 17],
        drive_scale_rad_per_ns: &[1.0; 17],
        t1_ns: &[120.0; 17],
        t2_ns: &[110.0; 17],
        steps: 600,
        ..CpuProgramOptions::default()
    };
    let reference = scheduled.propagate_cpu(&options).unwrap();
    let actual = scheduled.propagate_gpu(&gpu, &options).unwrap();
    assert_eq!(actual.dimension(), reference.dimension());
    for (a, b) in actual.density().iter().zip(reference.density()) {
        let distance = (a.real - b.real).hypot(a.imaginary - b.imaginary);
        assert!(distance <= 1e-6, "GPU {a:?}, CPU {b:?}, delta {distance}");
    }
    let expectation = |state: &cudaq_pulse::simulation::DensityResult| {
        state.probability(0).unwrap() - state.probability(1).unwrap()
    };
    assert!((expectation(&actual) - expectation(&reference)).abs() <= 1e-6);

    // Feed a non-diagonal, complex density back to both paths, exercising
    // cuDensityMat's column-major initial-state exchange in both directions.
    let options = CpuProgramOptions {
        initial_density: reference.density(),
        ..options
    };
    let expected = scheduled.propagate_cpu(&options).unwrap();
    let actual = scheduled.propagate_gpu(&gpu, &options).unwrap();
    for (a, b) in actual.density().iter().zip(expected.density()) {
        let distance = (a.real - b.real).hypot(a.imaginary - b.imaginary);
        assert!(distance <= 1e-6, "GPU {a:?}, CPU {b:?}, delta {distance}");
    }
}
