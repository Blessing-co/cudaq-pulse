// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use cudaq_pulse::{
    BuildResult, CompileOptions, ControllerLimits, LoopMode, Schedule, Target, compile,
    controller::check, kernel, system::QuantumSystem,
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Fixture {
    system: Value,
    detector: Vec<String>,
    feedback: Vec<String>,
}

fn fixture() -> (Target, Fixture) {
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/unsynced_controller_limits.json"
    ))
    .unwrap();
    let target = QuantumSystem::from_dict(&fixture.system)
        .unwrap()
        .target()
        .unwrap();
    (target, fixture)
}

#[kernel]
fn detector_round(trips: i64, mode: LoopMode) -> BuildResult<()> {
    let mut line_a = readout_line(&qudit(0)?)?;
    let mut line_b = readout_line(&qudit(1)?)?;
    repeat(0..trips, mode, {
        readout(&mut line_a, square(40, 0.05)?)?;
        readout(&mut line_b, square(48, 0.05)?)?;
    })?;
    Ok(())
}

#[kernel]
fn feedback_round() -> BuildResult<()> {
    let mut line_a = drive_line(&qudit(0)?)?;
    let mut line_b = drive_line(&qudit(1)?)?;
    let mut acquisition = readout_line(&qudit(0)?)?;
    let outcome = readout(&mut acquisition, square(40, 0.05)?)?;
    sync(&mut acquisition, &mut line_a)?;
    repeat(0..100_i64, LoopMode::Recorded, {
        if outcome {
            drive(&mut line_a, square(8, 0.1)?)?;
        }
        wait(&mut line_a, 3)?;
        drive(&mut line_b, square(5, 0.1)?)?;
    })?;
    Ok(())
}

#[test]
fn out_of_step_controller_checks_match_python_in_order() -> Result<(), Box<dyn std::error::Error>> {
    let (target, reference) = fixture();
    let detector = detector_round(&target, 100, LoopMode::Recorded)?;
    let feedback = feedback_round(&target)?;
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };
    for (kernel, limits, expected) in [
        (
            detector,
            ControllerLimits {
                detectors: &[(0, 0), (1, 0)],
                detector_recovery_cycles: 30,
                ..ControllerLimits::default()
            },
            reference.detector,
        ),
        (
            feedback,
            ControllerLimits {
                feedback_latency_cycles: 500,
                ..ControllerLimits::default()
            },
            reference.feedback,
        ),
    ] {
        let scheduled = compile(&kernel, &options)?.lower(&[])?;
        let found = scheduled.check_limits(&limits)?;
        assert!(!found.needs_summary);
        assert!(found.unresolved.is_empty());
        assert_eq!(found.violation_count, expected.len() as u64);
        assert_eq!(found.violations, expected);
        assert_eq!(check(&scheduled, Some(&limits))?.violations, expected);
    }
    Ok(())
}

#[test]
fn out_of_step_detector_replay_keeps_the_unhandled_summary_at_its_bound()
-> Result<(), Box<dyn std::error::Error>> {
    let (target, _) = fixture();
    let kernel = detector_round(&target, (1 << 16) + 1, LoopMode::Recorded)?;
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };
    let scheduled = compile(&kernel, &options)?.lower(&[])?;
    let limits = ControllerLimits {
        detectors: &[(0, 0), (1, 0)],
        detector_recovery_cycles: 30,
        ..ControllerLimits::default()
    };
    let found = scheduled.check_limits(&limits)?;
    assert!(found.needs_summary);
    assert!(found.violations.is_empty());
    Ok(())
}

#[test]
fn detector_replay_preserves_other_controller_checks() -> Result<(), Box<dyn std::error::Error>> {
    let (target, _) = fixture();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        passes: &[],
        ..CompileOptions::default()
    };
    let retained =
        compile(&detector_round(&target, 100, LoopMode::Recorded)?, &options)?.lower(&[])?;
    let expanded =
        compile(&detector_round(&target, 100, LoopMode::Expanded)?, &options)?.lower(&[])?;
    let native = ControllerLimits {
        detectors: &[(0, 0), (1, 0)],
        detector_recovery_cycles: 30,
        waveform_samples: Some(32),
        max_events: Some(10),
        ..ControllerLimits::default()
    };
    let replay = retained.check_limits(&native)?;
    let explicit = expanded.check_limits(&native)?;
    assert_eq!(replay, explicit);
    assert!(
        replay
            .violations
            .iter()
            .any(|line| line.contains("200 drives and readouts"))
    );
    assert!(
        replay
            .violations
            .iter()
            .any(|line| line.contains("waveforms take 48 samples"))
    );

    let memory = ControllerLimits {
        max_pulses: Some(1),
        ..ControllerLimits::default()
    };
    let held = retained.check_limits(&memory)?.violations;
    assert!(!held.is_empty());
    let combined = retained.check_limits(&ControllerLimits {
        max_pulses: Some(1),
        ..native
    })?;
    assert_eq!(combined.violations, [held, replay.violations].concat());
    Ok(())
}
