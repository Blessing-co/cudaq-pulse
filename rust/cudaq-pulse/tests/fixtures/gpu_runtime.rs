// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{self, Command},
    time::{SystemTime, UNIX_EPOCH},
};

use cudaq_pulse::{Error, gpu::GpuRuntimeError};

pub(crate) fn diagnostic_fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap()
}

pub(crate) fn assert_gpu_metadata(error: &GpuRuntimeError, expected: &serde_json::Value) {
    assert!(std::error::Error::source(error).is_some_and(|cause| cause.is::<Error>()));
    assert!(error.error_code().is_none() && expected["code"].is_null());
    assert!(error.location().is_none() && expected["location"].is_null());
    let problems: Vec<_> = error
        .problems()
        .map(|problem| serde_json::json!({"message": problem.message, "fix": problem.fix}))
        .collect();
    assert_eq!(serde_json::json!(problems), expected["problems"]);
}

pub(crate) struct FixtureDirectory(pub(crate) PathBuf);

impl FixtureDirectory {
    pub(crate) fn new() -> Self {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let path = env::temp_dir().join(format!(
            "cudaq-pulse-mock-gpu-{}-{}",
            process::id(),
            stamp.as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    pub(crate) fn build_runtime(&self, devices: i32, status: i32) -> PathBuf {
        self.build_library(
            &format!("runtime-{devices}-{status}"),
            &[
                &format!("-DMOCK_GPU_COUNT={devices}"),
                &format!("-DMOCK_GPU_STATUS={status}"),
            ],
        )
    }

    pub(crate) fn build_library(&self, filename: &str, flags: &[&str]) -> PathBuf {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let path = self
            .0
            .join(format!("{filename}.{}", env::consts::DLL_EXTENSION));
        let shared = if cfg!(target_os = "macos") {
            "-dynamiclib"
        } else {
            "-shared"
        };
        let output = Command::new(env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(["-std=c++20", shared, "-fPIC", "-I"])
            .arg(manifest.join("../../core/runtime/cudm"))
            .args(flags)
            .arg(manifest.join("tests/fixtures/gpu_runtime.cpp"))
            .arg("-o")
            .arg(&path)
            .output()
            .expect("run the C++ compiler for the mock runtime");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        path
    }
}

impl Drop for FixtureDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
