// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{path::Path, process::Command};

use serde_json::Value;

#[test]
fn doctor_writes_the_selected_system_report_to_a_caller_stream() {
    let mut out = Vec::new();
    let code =
        cudaq_pulse::doctor::run(["--json", "--system", "transmon_lattice:4"], &mut out).unwrap();
    let report: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(code, 0);
    assert_eq!(report["exit_code"], 0);
    assert_eq!(report["name"], "transmon_lattice:4");
    assert_eq!(report["layout"], serde_json::json!([0, 1, 2, 3]));

    out.clear();
    let error = cudaq_pulse::doctor::run(["--system"], &mut out).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    assert!(error.to_string().contains("--system needs a name or file"));
    assert!(out.is_empty());
}

#[test]
fn doctor_editor_mode_prints_the_rust_setup() {
    let doctor = env!("CARGO_BIN_EXE_cudaq-pulse-doctor");
    let editor = Command::new(doctor).arg("--setup-editor").output().unwrap();
    assert!(editor.status.success());
    let output = String::from_utf8(editor.stdout).unwrap();
    for instruction in ["rust-analyzer", "cudaq_pulse::prelude::*", "cargo clippy"] {
        assert!(output.contains(instruction), "{output}");
    }

    let rejected = Command::new(doctor)
        .args(["--setup-editor", "--json"])
        .output()
        .unwrap();
    assert_eq!(rejected.status.code(), Some(2));
    assert!(rejected.stdout.is_empty());
    assert!(
        String::from_utf8(rejected.stderr)
            .unwrap()
            .contains("--json does not apply to --setup-editor")
    );
}

#[test]
fn doctor_checks_compilation_cpu_and_the_process_system() {
    let output = Command::new(env!("CARGO_BIN_EXE_cudaq-pulse-doctor"))
        .args(["--allow-no-gpu", "--json"])
        .env("CUDAQ_PULSE_QUANTUM_SYSTEM", "transmon_lattice:4")
        .env_remove("CUDM_RUNTIME_LIB")
        .env_remove("CUDAQ_PULSE_CUDA")
        .output()
        .unwrap();
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(output.status.success(), "{report}");
    assert_eq!(report["exit_code"], 0);
    assert_eq!(report["compiler"]["ok"], true);
    assert_eq!(report["cpu_simulation"]["ok"], true);
    assert_eq!(
        report["process_quantum_system"]["name"],
        "transmon_lattice:4"
    );
    assert_eq!(
        report["process_quantum_system"]["layout"],
        serde_json::json!([0, 1, 2, 3])
    );
}

#[cfg(target_os = "macos")]
#[test]
fn compiler_only_doctor_reports_unconfigured_gpu_and_process_system() {
    let output = Command::new(env!("CARGO_BIN_EXE_cudaq-pulse-doctor"))
        .arg("--json")
        .env_remove("CUDM_RUNTIME_LIB")
        .env_remove("CUDAQ_PULSE_CUDA")
        .env_remove("CUDAQ_PULSE_QUANTUM_SYSTEM")
        .output()
        .unwrap();
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(output.status.success(), "{report}");
    assert_eq!(report["exit_code"], 0);
    assert_eq!(report["compiler"]["ok"], true);
    assert_eq!(report["cpu_simulation"]["ok"], true);

    let gpu = &report["gpu_simulation"];
    assert_eq!(gpu["checked"], true);
    assert_eq!(gpu["ok"], true);
    assert_eq!(gpu["available"], false);
    let oracle: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap();
    assert_eq!(
        gpu["message"],
        oracle["gpu_support_not_built"]["exact_message"]
    );
    assert_eq!(
        report["process_quantum_system"],
        serde_json::json!({ "ok": true, "name": null })
    );
}

#[test]
fn doctor_reports_invalid_gpu_runtime_overrides_like_python() {
    let oracle: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/frontend_diagnostics.json"
    ))
    .unwrap();
    for case in oracle["gpu_runtime_invalid_overrides"].as_array().unwrap() {
        let output = Command::new(env!("CARGO_BIN_EXE_cudaq-pulse-doctor"))
            .arg("--json")
            .env("CUDM_RUNTIME_LIB", case["path"].as_str().unwrap())
            .env_remove("CUDAQ_PULSE_CUDA")
            .env_remove("CUDAQ_PULSE_QUANTUM_SYSTEM")
            .output()
            .unwrap();
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(output.status.code(), Some(1), "{report}");
        assert_eq!(report["gpu_simulation"]["checked"], true, "{report}");
        assert_eq!(report["gpu_simulation"]["ok"], false, "{report}");
        assert_eq!(report["gpu_simulation"]["available"], false, "{report}");
        assert_eq!(report["gpu_simulation"]["message"], case["exact_message"]);
    }
}

#[test]
fn doctor_reads_system_files_and_reports_missing_paths() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/systems/surface17-inline.json");
    for (path, code) in [(file.clone(), 0), (file.with_extension("absent.json"), 1)] {
        let output = Command::new(env!("CARGO_BIN_EXE_cudaq-pulse-doctor"))
            .args(["--json", "--system"])
            .arg(path)
            .output()
            .unwrap();
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(output.status.code(), Some(code), "{report}");
        assert_eq!(report["exit_code"], code);
        if code == 0 {
            assert_eq!(report["name"], "transmon_surface17");
            assert_eq!(report["layout"].as_array().unwrap().len(), 17);
        } else {
            assert!(
                report["error"]
                    .as_str()
                    .unwrap()
                    .contains("could not read quantum system")
            );
        }
    }
}

#[test]
fn doctor_reports_a_directory_as_a_system_file_problem() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let spec = format!("{}{sep}", path.display(), sep = std::path::MAIN_SEPARATOR);
    let names = cudaq_pulse::system::available_quantum_systems().join(", ");
    let message = format!(
        "{spec} is a directory, not a system file; give the path of a system file, \
         such as {}, or a registered name: {names}",
        path.join("lab.json").display()
    );
    let mut out = Vec::new();
    let code = cudaq_pulse::doctor::run(["--json", "--system", &spec], &mut out).unwrap();
    let report: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(code, 1);
    assert_eq!(report["exit_code"], 1);
    assert_eq!(report["ok"], false);
    assert_eq!(report["error"], message);
    assert_eq!(
        report["problems"],
        serde_json::json!([{"path": "", "message": message, "fix": "", "file": spec}])
    );
    out.clear();
    let code = cudaq_pulse::doctor::run(["--system", &spec], &mut out).unwrap();
    assert_eq!(code, 1);
    assert!(String::from_utf8(out).unwrap().contains(&message));
}
