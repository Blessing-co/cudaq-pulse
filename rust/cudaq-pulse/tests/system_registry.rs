// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    env,
    path::Path,
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use cudaq_pulse::system::{
    QuantumSystem, SystemError, available_quantum_systems, register_quantum_system,
};
use serde_json::json;

fn inline_system(frequency: f64) -> Result<QuantumSystem, SystemError> {
    QuantumSystem::from_dict(&json!({
        "name": "inline",
        "qudits": [
            {"index": 0, "frequency_hz": frequency, "anharmonicity_hz": -2e8, "t1_us": 0.0, "t2_star_us": 0.0},
            {"index": 2, "frequency_hz": frequency + 1e8, "anharmonicity_hz": -2e8, "t1_us": 0.0, "t2_star_us": 0.0},
        ],
    }))
}

#[test]
fn registry_names_and_arguments_round_trip() -> Result<(), Box<dyn std::error::Error>> {
    let name = "rust-registry-lab";
    register_quantum_system(name, |argument| {
        let frequency = match argument {
            Some("fast:cal") => 5.1e9,
            None => 5.0e9,
            _ => panic!("wrong factory argument: {argument:?}"),
        };
        inline_system(frequency)
    })?;
    let names = available_quantum_systems();
    assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(names.iter().any(|name| name == "transmon_surface17"));
    assert!(names.iter().any(|candidate| candidate == name));
    assert_eq!(
        QuantumSystem::from_spec(name)?
            .qudit(0)
            .unwrap()
            .frequency
            .compiler_hz(),
        5.0e9
    );

    let spec = "rust-registry-lab:fast:cal";
    let system = QuantumSystem::from_spec(spec)?;
    assert_eq!(system.name(), spec);
    assert_eq!(system.source(), format!("quantum system {spec}"));
    assert_eq!(system.qudit(0).unwrap().frequency.compiler_hz(), 5.1e9);
    let mut reference = system.as_dict();
    assert_eq!(
        reference,
        json!({"format": "cudaq-pulse.system/1", "name": spec, "layout": [0, 2]})
    );
    reference["layout"] = json!([2, 0]);
    let reordered = QuantumSystem::from_dict(&reference)?;
    assert_eq!(reordered.layout(), &[2, 0]);
    assert_eq!(reordered.source(), "data");
    assert_eq!(reordered.as_dict(), reference);

    for invalid in ["", "with:colon", " whitespace"] {
        assert!(matches!(
            register_quantum_system(invalid, |_| inline_system(5.0e9)),
            Err(SystemError::Definition(_))
        ));
    }
    Ok(())
}

#[test]
fn process_registry_uses_cached_factory() -> Result<(), Box<dyn std::error::Error>> {
    const SPEC: &str = "rust-registry-process-test";
    const CHILD: &str = "CUDAQ_PULSE_TEST_PROCESS_REGISTRY";
    if env::var_os(CHILD).is_none() {
        let result = Command::new(env::current_exe()?)
            .args(["--exact", "process_registry_uses_cached_factory"])
            .env(CHILD, "1")
            .env("CUDAQ_PULSE_QUANTUM_SYSTEM", SPEC)
            .output()?;
        assert!(
            result.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        return Ok(());
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    register_quantum_system(SPEC, move |_| {
        counted.fetch_add(1, Ordering::Relaxed);
        inline_system(5.0e9)
    })?;
    let first = QuantumSystem::from_env()?;
    let second = QuantumSystem::from_env()?;
    assert_eq!(first.name(), SPEC);
    assert_eq!(second.name(), SPEC);
    assert_eq!(first.source(), format!("quantum system {SPEC}"));
    assert!(std::ptr::eq(first.source(), second.source()));
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    register_quantum_system(SPEC, |_| inline_system(5.2e9))?;
    let replaced = QuantumSystem::from_env()?;
    assert_eq!(replaced.qudit(0).unwrap().frequency.compiler_hz(), 5.2e9);
    Ok(())
}

#[test]
fn process_system_can_resolve_an_absolute_file_from_another_directory()
-> Result<(), Box<dyn std::error::Error>> {
    const CHILD: &str = "CUDAQ_PULSE_TEST_PROCESS_SYSTEM_FILE";
    if env::var_os(CHILD).is_some() {
        let system = QuantumSystem::from_env()?;
        assert_eq!(system.name(), "transmon_surface17");
        assert_eq!(system.layout().len(), 17);
        return Ok(());
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/systems/surface17-inline.json")
        .canonicalize()?;
    let result = Command::new(env::current_exe()?)
        .args([
            "--exact",
            "process_system_can_resolve_an_absolute_file_from_another_directory",
        ])
        .current_dir(env::temp_dir())
        .env(CHILD, "1")
        .env("CUDAQ_PULSE_QUANTUM_SYSTEM", path)
        .output()?;
    assert!(
        result.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(())
}

#[test]
fn registry_refuses_recursive_resolution() -> Result<(), Box<dyn std::error::Error>> {
    let name = "rust-registry-recursive";
    register_quantum_system(name, move |_| QuantumSystem::from_spec(name))?;
    let error = QuantumSystem::from_spec(name)
        .err()
        .expect("recursive factory must fail");
    assert!(
        error
            .to_string()
            .contains("recursive quantum system factory")
    );
    register_quantum_system(name, |_| inline_system(5.0e9))?;
    assert_eq!(QuantumSystem::from_spec(name)?.name(), name);
    Ok(())
}
