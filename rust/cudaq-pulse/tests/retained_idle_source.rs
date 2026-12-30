// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, ErrorCode, ErrorKind, EventKind, IdleAlign,
    IdleReplacement, IdleReplacementError, IdleWindow, IrLevel, LoopMode, Schedule, Scheduled,
    Target, compile_for_idle, kernel, system::QuantumSystem,
};

const UNCOMPARED: &str = "left alone: with it filled the schedule lists the rounds of the kernel's loops in loops of another shape, and whether an operation moved was not checked: the kernel's operations run more than 65536 times, the most that are compared one by one";

fn ladder() -> Target {
    let definition = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/retained_idle_ladder.json"
    ))
    .unwrap();
    QuantumSystem::from_dict(&definition)
        .unwrap()
        .target()
        .unwrap()
}

fn window_shape(window: &IdleWindow) -> (i64, i64, i64, usize, String) {
    (
        window.interval.qudit,
        window.interval.start_cycles,
        window.interval.end_cycles,
        window.rounds(),
        window.result(),
    )
}

fn expect_windows(actual: &[IdleWindow], expected: &[(i64, i64, i64, usize, &str)]) {
    let actual = actual.iter().map(window_shape).collect::<Vec<_>>();
    let expected = expected
        .iter()
        .map(|&(q, start, end, rounds, message)| (q, start, end, rounds, message.to_string()))
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

fn timing_message(error: IdleReplacementError) -> String {
    let IdleReplacementError::Compile(error) = error else {
        panic!("expected a compile diagnostic, got {error}");
    };
    assert_eq!(error.kind(), ErrorKind::Timing);
    assert_eq!(error.error_code(), Some(ErrorCode::Timing));
    error.to_string()
}

fn expect_drive_exposure(schedule: &Scheduled, expected: [(i64, i64); 3]) {
    let exposure = schedule.exposure(&Default::default()).unwrap();
    for (qudit, drive_cycles) in expected {
        let actual = exposure
            .rows()
            .iter()
            .filter(|row| row.qudit == qudit)
            .map(|row| row.drive_cycles * row.rounds)
            .sum::<i64>();
        assert_eq!(actual, drive_cycles, "drive exposure of qudit {qudit}");
    }
}

#[kernel]
fn rounds_the_fill_evens_out(trips: i64) -> BuildResult<()> {
    let a = qudit(2)?;
    let b = qudit(0)?;
    let c = qudit(1)?;
    let mut da = drive_line(&a)?;
    let mut db = drive_line(&b)?;
    let mut dc = drive_line(&c)?;
    let mut ra = readout_line(&a)?;
    let mut rb = readout_line(&b)?;
    let mut rc = readout_line(&c)?;
    repeat(0..trips, LoopMode::Recorded, {
        sync(&mut ra, &mut da, &mut db, &mut rc, &mut rb)?;
        repeat(0..2, LoopMode::Expanded, {
            sync(&mut rb, &mut db, &mut dc, &mut ra)?;
        })?;
        wait(&mut rb, 1000)?;
        repeat(0..12, LoopMode::Expanded, {
            wait(&mut dc, 1000)?;
        })?;
    })?;
    Ok(())
}

enum Extra {
    None,
    LeadingDrive,
    TrailingDrive,
    OverlappingDrive,
    TrailingLoop,
}

#[kernel]
fn synced_waits(trips: i64, extra: Extra, #[runtime] cycles: i64) -> BuildResult<()> {
    let a = qudit(2)?;
    let b = qudit(0)?;
    let c = qudit(1)?;
    let mut da = drive_line(&a)?;
    let mut db = drive_line(&b)?;
    let mut dc = drive_line(&c)?;
    let mut ra = readout_line(&a)?;
    let mut rb = readout_line(&b)?;
    let mut rc = readout_line(&c)?;
    if matches!(extra, Extra::LeadingDrive) {
        drive(&mut da, gaussian(40, 0.3, 10)?)?;
    }
    sync(&mut dc, &mut db, &mut ra)?;
    sync(&mut dc, &mut ra, &mut da, &mut rb, &mut db, &mut rc)?;
    repeat(0..trips, LoopMode::Recorded, {
        sync(&mut da, &mut dc)?;
        sync(&mut ra, &mut dc)?;
        wait(&mut ra, cycles.clone())?;
    })?;
    match extra {
        Extra::None | Extra::LeadingDrive => {}
        Extra::TrailingDrive => {
            sync(&mut ra, &mut da)?;
            drive(&mut da, gaussian(40, 0.3, 10)?)?;
        }
        Extra::OverlappingDrive => {
            drive(&mut da, gaussian(40, 0.3, 10)?)?;
        }
        Extra::TrailingLoop => {
            sync(&mut dc, &mut ra, &mut da, &mut rb, &mut db, &mut rc)?;
            repeat(0..80, LoopMode::Recorded, {
                wait(&mut ra, cycles.clone())?;
            })?;
        }
    }
    Ok(())
}

#[kernel]
fn one(carrier: i64, _window_cycles: i64) -> BuildResult<()> {
    let mut line = drive_line(&qudit(carrier)?)?;
    drive(&mut line, gaussian(40, 0.2, 10)?)
}

#[kernel]
fn two(carrier: i64, _window_cycles: i64) -> BuildResult<()> {
    let mut line = drive_line(&qudit(carrier)?)?;
    wait(&mut line, 20)?;
    drive(&mut line, gaussian(40, 0.2, 10)?)?;
    wait(&mut line, 40)?;
    drive(&mut line, gaussian(40, 0.2, 10)?)
}

#[kernel]
fn steady_gap(other_drives: bool) -> BuildResult<()> {
    let mut first = drive_line(&qudit(0)?)?;
    let mut second = drive_line(&qudit(1)?)?;
    repeat(0..32, LoopMode::Recorded, {
        drive(&mut first, square(40, 0.1)?)?;
        sync(&mut first, &mut second)?;
        if other_drives {
            drive(&mut second, square(200, 0.2)?)?;
        } else {
            wait(&mut second, 200)?;
        }
        sync(&mut first, &mut second)?;
    })?;
    drive(&mut first, square(40, 0.2)?)
}

#[test]
fn a_forward_budget_refusal_keeps_the_other_resource_constrained_fills() {
    let target = ladder();
    let kernel = rounds_the_fill_evens_out(&target, 6_000).unwrap();
    let rule = IdleReplacement {
        threshold_cycles: 100,
        fill: Some(&one),
        align: IdleAlign::Start,
        leading: true,
        trailing: true,
        ..IdleReplacement::default()
    };
    let try_policy = |schedule| {
        let options = CompileOptions {
            schedule,
            ..CompileOptions::default()
        };
        compile_for_idle(&kernel, &options)
            .unwrap()
            .lower(&[])
            .unwrap()
            .replace_idle(&target, &rule)
    };
    let error = timing_message(try_policy(Schedule::Asap).unwrap_err());
    assert!(error.contains("whether an operation moved was not checked"));
    let constrained = try_policy(Schedule::Rcp).unwrap();
    expect_windows(
        &constrained.windows,
        &[
            (0, 1_000, 12_000, 5_999, "left alone: its rounds differ"),
            (0, 0, 1_000, 6_000, "filled by one()"),
            (0, 71_989_000, 72_000_000, 1, "filled by one()"),
            (2, 0, 1_000, 5_999, UNCOMPARED),
            (2, 71_977_000, 72_000_000, 1, "filled by one()"),
        ],
    );
    expect_drive_exposure(&constrained.schedule, [(0, 240_040), (1, 0), (2, 40)]);
}

#[test]
fn a_backward_timing_difference_is_checked_at_the_cap_after_specialization() {
    let target = ladder();
    let rule = IdleReplacement {
        threshold_cycles: 100,
        fill: Some(&one),
        align: IdleAlign::Start,
        leading: true,
        trailing: true,
        ..IdleReplacement::default()
    };
    let compile_policy = |schedule, rounds| {
        let options = CompileOptions {
            schedule,
            ..CompileOptions::default()
        };
        compile_for_idle(
            &synced_waits(&target, rounds, Extra::None).unwrap(),
            &options,
        )
        .unwrap()
    };
    let try_alap = |rounds| {
        compile_policy(Schedule::Alap, rounds)
            .lower(&[Argument::Integer(1_000)])
            .unwrap()
            .replace_idle(&target, &rule)
    };
    let moved = timing_message(try_alap(65_536).unwrap_err());
    assert!(moved.contains("starts at cycle 131068000 instead of 65534000"));
    let uncompared = timing_message(try_alap(65_537).unwrap_err());
    assert!(uncompared.contains("whether an operation moved was not checked"));

    let compiled = compile_policy(Schedule::AlapRcp, 65_537);
    for cycles in [1_000, 2_000, 1_000] {
        let base = compiled.lower(&[Argument::Integer(cycles)]).unwrap();
        let constrained = base.replace_idle(&target, &rule).unwrap();
        expect_windows(
            &constrained.windows,
            &[
                (0, 0, 65_537 * cycles, 1, "filled by one()"),
                (
                    1,
                    0,
                    cycles,
                    65_536,
                    "left alone: its tone plays or changes at the start of the next round",
                ),
                (1, 65_536 * cycles, 65_537 * cycles, 1, "filled by one()"),
                (2, 0, 65_537 * cycles, 1, UNCOMPARED),
            ],
        );
        expect_drive_exposure(&base, [(0, 0), (1, 0), (2, 0)]);
        expect_drive_exposure(&constrained.schedule, [(0, 40), (1, 40), (2, 0)]);
    }
    assert_eq!(compiled.cache_info().hits, 1);
}

#[test]
fn retained_idle_fills_keep_an_authored_drive_and_respect_a_second_loop() {
    const NEXT_TONE: &str = "left alone: its tone plays or changes at the start of the next round";
    let target = ladder();
    let rule = IdleReplacement {
        threshold_cycles: 100,
        qudits: Some(&[0, 1]),
        fill: Some(&one),
        align: IdleAlign::Start,
        leading: true,
        trailing: true,
    };
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let replace = |extra| {
        let kernel = synced_waits(&target, 8, extra).unwrap();
        compile_for_idle(&kernel, &options)
            .unwrap()
            .lower(&[Argument::Integer(1_000)])
            .unwrap()
            .replace_idle(&target, &rule)
            .unwrap()
    };

    let drive = replace(Extra::TrailingDrive);
    expect_windows(
        &drive.windows,
        &[
            (0, 0, 8_040, 1, "filled by one()"),
            (1, 0, 1_000, 7, NEXT_TONE),
            (1, 7_000, 8_040, 1, "filled by one()"),
        ],
    );
    expect_drive_exposure(&drive.schedule, [(0, 40), (1, 40), (2, 40)]);

    let leading = replace(Extra::LeadingDrive);
    expect_windows(
        &leading.windows,
        &[
            (0, 40, 8_040, 1, "filled by one()"),
            (1, 40, 1_040, 7, "left alone: its rounds differ"),
            (1, 7_040, 8_040, 1, "filled by one()"),
        ],
    );
    expect_drive_exposure(&leading.schedule, [(0, 40), (1, 40), (2, 40)]);

    let overlapping = replace(Extra::OverlappingDrive);
    expect_windows(
        &overlapping.windows,
        &[
            (0, 0, 8_000, 1, "filled by one()"),
            (1, 0, 1_000, 7, NEXT_TONE),
            (1, 7_000, 8_000, 1, "filled by one()"),
        ],
    );
    expect_drive_exposure(&overlapping.schedule, [(0, 40), (1, 40), (2, 40)]);

    let loops = replace(Extra::TrailingLoop);
    expect_windows(
        &loops.windows,
        &[
            (0, 0, 8_000, 1, "filled by one()"),
            (0, 8_000, 88_000, 1, "filled by one()"),
            (1, 0, 1_000, 7, NEXT_TONE),
            (1, 7_000, 8_000, 1, "filled by one()"),
            (1, 8_000, 88_000, 1, "filled by one()"),
        ],
    );
    expect_drive_exposure(&loops.schedule, [(0, 80), (1, 80), (2, 0)]);
}

#[test]
fn retained_idle_fills_preserve_waits_between_drives() {
    let target = ladder();
    let kernel = synced_waits(&target, 8, Extra::TrailingDrive).unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let filled = compile_for_idle(&kernel, &options)
        .unwrap()
        .lower(&[Argument::Integer(1_000)])
        .unwrap()
        .replace_idle(
            &target,
            &IdleReplacement {
                threshold_cycles: 200,
                qudits: Some(&[0, 1]),
                fill: Some(&two),
                align: IdleAlign::Start,
                leading: true,
                trailing: true,
            },
        )
        .unwrap();
    expect_windows(
        &filled.windows,
        &[
            (0, 0, 8_040, 1, "filled by two()"),
            (
                1,
                0,
                1_000,
                7,
                "left alone: its tone plays or changes at the start of the next round",
            ),
            (1, 7_000, 8_040, 1, "filled by two()"),
        ],
    );
    expect_drive_exposure(&filled.schedule, [(0, 80), (1, 80), (2, 40)]);
    let table = filled.schedule.events(-1).unwrap();
    let mut drives: Vec<_> = table
        .root_events()
        .iter()
        .filter(|event| event.operation() == Some("drive"))
        .map(|event| {
            (
                event.qudit().unwrap(),
                event.start().unwrap(),
                event.duration_cycles().unwrap(),
            )
        })
        .collect();
    drives.sort_unstable();
    assert_eq!(
        drives,
        [
            (0, 20, 40),
            (0, 100, 40),
            (1, 7_020, 40),
            (1, 7_100, 40),
            (2, 8_000, 40)
        ]
    );
}

#[test]
fn steady_idle_fills_keep_each_drive_train_compact() {
    let target = ladder();
    let kernel = steady_gap(&target, true).unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let filled = compile_for_idle(&kernel, &options)
        .unwrap()
        .lower(&[])
        .unwrap()
        .replace_idle(
            &target,
            &IdleReplacement {
                threshold_cycles: 200,
                qudits: Some(&[0]),
                fill: Some(&two),
                align: IdleAlign::Start,
                ..IdleReplacement::default()
            },
        )
        .unwrap();
    expect_windows(&filled.windows, &[(0, 40, 240, 32, "filled by two()")]);
    expect_drive_exposure(&filled.schedule, [(0, 3_880), (1, 6_400), (2, 0)]);

    let table = filled.schedule.events(-1).unwrap();
    let events = table.root_events();
    assert_eq!(events[0].kind, EventKind::Loop { trips: 32 });
    let starts: Vec<_> = events[1..events[0].subtree_end]
        .iter()
        .filter(|event| event.operation() == Some("drive") && event.qudit() == Some(0))
        .map(|event| {
            assert_eq!(event.shifts, [Some(240)]);
            assert_eq!(event.duration_cycles(), Some(40));
            event.start().unwrap()
        })
        .collect();
    assert_eq!(starts, [0, 60, 140]);
    assert_eq!(filled.schedule.duration_cycles().unwrap(), 7_720);
}

#[test]
fn steady_idle_fills_use_the_resource_constrained_policy_for_each_window() {
    const LANES: &str = "left alone: its fill would move another operation under this schedule policy's drive lanes";
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/parity/idle_replacement.json")).unwrap();
    let one_lane = fixture["drive_lane_cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["lanes"] == 1)
        .unwrap();
    let target = Target::from_json(one_lane["target"].to_string()).unwrap();
    let rule = IdleReplacement {
        threshold_cycles: 200,
        qudits: Some(&[0]),
        fill: Some(&two),
        align: IdleAlign::Start,
        ..IdleReplacement::default()
    };
    for schedule in [Schedule::Rcp, Schedule::AlapRcp] {
        let options = CompileOptions {
            schedule,
            ..CompileOptions::default()
        };
        for (other_drives, result, exposure) in [
            (true, LANES, [(0, 1_320), (1, 6_400), (2, 0)]),
            (false, "filled by two()", [(0, 3_880), (1, 0), (2, 0)]),
        ] {
            let kernel = steady_gap(&target, other_drives).unwrap();
            let authored = compile_for_idle(&kernel, &options)
                .unwrap()
                .lower(&[])
                .unwrap();
            let outcome = authored.replace_idle(&target, &rule).unwrap();
            expect_windows(&outcome.windows, &[(0, 40, 240, 32, result)]);
            expect_drive_exposure(&outcome.schedule, exposure);
            if other_drives {
                assert_eq!(
                    outcome.schedule.mlir(IrLevel::Pulse).unwrap(),
                    authored.mlir(IrLevel::Pulse).unwrap()
                );
            }
        }
    }
}
