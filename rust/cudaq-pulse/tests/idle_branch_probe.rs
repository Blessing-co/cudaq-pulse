// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use cudaq_pulse::{
    BuildResult, CompileOptions, IdleReplacement, IdleWindowStatus, Schedule, compile_for_idle,
    kernel, system::QuantumSystem,
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Fixture {
    system: Value,
    window: (i64, i64, i64, usize, bool, String),
}

#[kernel]
fn branch_host() -> BuildResult<()> {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let c = qudit(2)?;
    let mut da = drive_line(&a)?;
    let mut db = drive_line(&b)?;
    let mut dc = drive_line(&c)?;
    let mut ra = readout_line(&a)?;
    let mut rc = readout_line(&c)?;
    drive(&mut da, square(40, 0.1)?)?;
    drive(&mut db, square(40, 0.1)?)?;
    sync(&mut da, &mut db, &mut dc, &mut ra, &mut rc)?;
    let outcome = readout(&mut rc, square(200, 0.05)?)?;
    drive(&mut db, square(2000, 0.01)?)?;
    sync(&mut da, &mut db, &mut dc, &mut ra, &mut rc)?;
    if outcome {
        drive(&mut da, square(40, 0.2)?)?;
    }
    sync(&mut da, &mut db, &mut dc, &mut ra, &mut rc)?;
    drive(&mut da, square(40, 0.1)?)
}

#[kernel]
fn branch_probe_fill(carrier: i64, _window: i64) -> BuildResult<()> {
    let mut line = drive_line(&qudit(carrier)?)?;
    drive(&mut line, square(40, 0.1)?)
}

#[test]
fn plain_branch_probe_leaves_the_window_alone_like_python() -> Result<(), Box<dyn std::error::Error>>
{
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/idle_branch_probe.json"
    ))?;
    let system = QuantumSystem::from_dict(&fixture.system)?;
    let target = system.target()?;
    let kernel = branch_host(&target)?;
    let rule = IdleReplacement {
        threshold_cycles: 300,
        qudits: Some(&[0]),
        fill: Some(&branch_probe_fill),
        ..IdleReplacement::default()
    };

    for schedule in [
        Schedule::Asap,
        Schedule::Alap,
        Schedule::Rcp,
        Schedule::AlapRcp,
    ] {
        let plain = compile_for_idle(
            &kernel,
            &CompileOptions {
                schedule,
                ..CompileOptions::default()
            },
        )?
        .lower(&[])?;
        let placed = plain.replace_idle(&target, &rule)?;
        assert_eq!(
            placed.schedule.serialize()?,
            plain.serialize()?,
            "{schedule:?}"
        );
        let [window] = placed.windows.as_slice() else {
            panic!(
                "expected one branch-adjacent window, got {:?}",
                placed.windows
            );
        };
        assert_eq!(window.status, IdleWindowStatus::BranchAdjacent);
        assert_eq!(
            (
                window.interval.qudit,
                window.interval.start_cycles,
                window.interval.end_cycles,
                window.rounds(),
                window.fill_start_cycles.is_some(),
                window.result()
            ),
            fixture.window,
            "{schedule:?}",
        );
    }
    Ok(())
}
