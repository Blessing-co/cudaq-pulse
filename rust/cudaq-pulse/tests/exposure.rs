// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, f64::consts::FRAC_PI_4, sync::OnceLock};

use cudaq_pulse::{
    BuildResult, CompileOptions, CouplingPump, ErrorCode, ErrorKind, IdleAlign, IdleFill,
    IdleReplacement, IdleReplacementError, IdleWindow, IdleWindowStatus, LoopMode, Module,
    PulseKind, ReadOptions, Schedule, Scheduled, Target, compile, compile_for_idle,
    exposure::{CoherenceTimes, Exposure},
    kernel,
    simulation::{CpuProgramOptions, SimOptions, simulate},
};
use serde::Deserialize;

#[test]
fn idle_replacement_display_matches_python() {
    use cudaq_pulse::{StaggeredIdleReplacement, Time};

    #[kernel]
    fn hold(carrier: i64, window: i64) -> BuildResult<()> {
        let mut drive_line = drive_line(&qudit(carrier)?)?;
        drive(&mut drive_line, square(window, 0.1)?)
    }

    #[kernel]
    fn staggered_hold(carrier: i64, window: i64, colour: usize) -> BuildResult<()> {
        let mut drive_line = drive_line(&qudit(carrier)?)?;
        drive(&mut drive_line, square(window, 0.1 * (colour + 1) as f64)?)
    }

    let expected: BTreeMap<String, String> = serde_json::from_str(include_str!(
        "../../../tests/parity/idle_replacement_display.json"
    ))
    .unwrap();
    let named = "tests.parity.make_idle_replacement_display_golden.hold";
    let staggered = "tests.parity.make_idle_replacement_display_golden.staggered_hold";
    let ordinary = IdleReplacement {
        threshold_cycles: 16,
        qudits: Some(&[2]),
        leading: true,
        trailing: true,
        align: IdleAlign::End,
        fill: Some(&hold),
    };
    let grouped = StaggeredIdleReplacement {
        threshold_cycles: 8,
        qudits: Some(&[0, 1, 2]),
        groups: &[&[0, 2], &[1]],
        trailing: true,
        ..StaggeredIdleReplacement::new(&staggered_hold)
    };
    let actual = [
        (
            "list",
            IdleReplacement {
                threshold_cycles: 64,
                ..IdleReplacement::default()
            }
            .to_string(),
        ),
        (
            "empty_leading",
            IdleReplacement {
                threshold_cycles: 8,
                leading: true,
                ..IdleReplacement::default()
            }
            .to_string(),
        ),
        ("named", ordinary.display_named(named).to_string()),
        (
            "time_threshold",
            IdleReplacement {
                threshold_cycles: 1250,
                qudits: Some(&[2, 0]),
                align: IdleAlign::Start,
                fill: Some(&hold),
                ..IdleReplacement::default()
            }
            .display_named(named)
            .with_threshold_time(&Time::from(1250))
            .to_string(),
        ),
        (
            "staggered",
            StaggeredIdleReplacement {
                threshold_cycles: 6,
                ..StaggeredIdleReplacement::new(&staggered_hold)
            }
            .display_named(staggered)
            .to_string(),
        ),
        ("groups", grouped.display_named(staggered).to_string()),
    ];
    assert_eq!(actual.len(), expected.len());
    for (case, observed) in actual {
        assert_eq!(observed, expected[case], "{case}");
    }
    assert!(
        ordinary
            .to_string()
            .starts_with("IdleReplacement(<unnamed fill>,")
    );
}

#[kernel]
fn cat_idle_host(busy: bool, continuing: bool) -> BuildResult<()> {
    let storage = qudit(0)?;
    let buffer = qudit(1)?;
    let other = qudit(2)?;
    let mut storage_line = drive_line(&storage)?;
    let mut other_line = drive_line(&other)?;
    if continuing {
        let mut coupling = coupling_line(&[storage, buffer])?;
        let pump = CouplingPump {
            frequency_hz: 1e9,
            followers: [(0, 2), (1, -1)],
        };
        let tone = coupling_tone(&coupling, pump)?;
        sync(&mut storage_line, &mut coupling)?;
        drive_coupling_with_tone(&mut coupling, square(32, 0.5)?, tone)?;
        shift_phase(tone, 0.25)?;
        sync(&mut storage_line, &mut coupling)?;
    }
    if busy {
        let mut buffer_line = drive_line(&buffer)?;
        sync(&mut storage_line, &mut other_line, &mut buffer_line)?;
        drive(&mut buffer_line, square(32, 0.2)?)?;
    } else {
        sync(&mut storage_line, &mut other_line)?;
    }
    drive(&mut other_line, square(64, 0.1)?)?;
    sync(&mut storage_line, &mut other_line)?;
    if continuing {
        let mut coupling = coupling_line(&[storage, buffer])?;
        let pump = CouplingPump {
            frequency_hz: 1e9,
            followers: [(0, 2), (1, -1)],
        };
        let tone = coupling_tone(&coupling, pump)?;
        sync(&mut storage_line, &mut coupling)?;
        drive_coupling_with_tone(&mut coupling, square(32, 0.5)?, tone)?;
        sync(&mut storage_line, &mut coupling)?;
    }
    Ok(())
}

#[test]
fn cat_pump_idle_fills_match_python_including_tones_and_conflicts() {
    use cudaq_pulse::system::{cat_chain, pump_fill};
    use serde_json::Value;

    let fixture: Value =
        serde_json::from_str(include_str!("../../../tests/parity/cat_pump_idle.json")).unwrap();
    let system = cat_chain(2).unwrap();
    let target = system.target().unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    for (name, busy, continuing, pump) in [
        ("new_resources", false, false, 1.0),
        ("busy_buffer", true, false, 1.0),
        ("continued_tone", false, true, 1.0),
        ("half_pump", false, false, 0.5),
    ] {
        let fill = pump_fill(&system, pump).unwrap();
        let rule = IdleReplacement {
            threshold_cycles: 16,
            qudits: Some(&[0]),
            leading: true,
            trailing: true,
            fill: Some(fill.as_ref()),
            ..IdleReplacement::default()
        };
        let kernel = cat_idle_host(&target, busy, continuing).unwrap();
        let ordinary = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
        let scheduled = if continuing {
            assert!(
                ordinary
                    .mlir(cudaq_pulse::IrLevel::Pulse)
                    .unwrap()
                    .contains("frame_phase_offset")
            );
            let error = ordinary.replace_idle(&target, &rule).unwrap_err();
            assert!(error.to_string().contains("compile_for_idle"), "{error}");
            compile_for_idle(&kernel, &options)
                .unwrap()
                .lower(&[])
                .unwrap()
        } else {
            ordinary
        };
        let result = scheduled.replace_idle(&target, &rule).unwrap();
        let expected = &fixture[name];
        let windows: Vec<_> = result
            .windows
            .iter()
            .map(|window| {
                (
                    window.interval.start_cycles,
                    window.interval.end_cycles,
                    window.status == IdleWindowStatus::Filled,
                    window.result(),
                )
            })
            .collect();
        assert_eq!(serde_json::json!(windows), expected["windows"], "{name}");
        if busy {
            assert_eq!(
                result.windows[0].status,
                IdleWindowStatus::OtherCarrierBusy(1)
            );
        }
        assert_eq!(
            result.schedule.duration_cycles().unwrap(),
            scheduled.duration_cycles().unwrap()
        );
        let detail = result.schedule.detail().unwrap();
        let mut drives: Vec<Value> = detail
            .pulses
            .iter()
            .filter(|pulse| pulse.kind == PulseKind::Drive)
            .map(|pulse| {
                let line = &detail.lines[pulse.line.unwrap()];
                let waveform = pulse.waveform(&detail).unwrap();
                let amplitude = waveform.params.as_ref().unwrap()["amplitude"]
                    .as_ref()
                    .unwrap();
                let cudaq_pulse::export::Expression::Scalar(amplitude) = amplitude else {
                    panic!("the fill retained a symbolic pump amplitude");
                };
                let amplitude = match amplitude {
                    cudaq_pulse::export::Scalar::Float(value) => *value,
                    cudaq_pulse::export::Scalar::Int(value) => *value as f64,
                    cudaq_pulse::export::Scalar::Bool(_) => {
                        panic!("a pump amplitude must be numeric")
                    }
                };
                serde_json::json!([
                    pulse.start_cycles,
                    pulse.duration_cycles,
                    line.role,
                    pulse.phase_rad,
                    amplitude,
                ])
            })
            .collect();
        drives.sort_by(|a, b| {
            a[0].as_i64()
                .cmp(&b[0].as_i64())
                .then_with(|| a[1].as_i64().cmp(&b[1].as_i64()))
                .then_with(|| a[2].as_str().cmp(&b[2].as_str()))
                .then_with(|| a[4].as_f64().unwrap().total_cmp(&b[4].as_f64().unwrap()))
        });
        let reference = expected["drives"].as_array().unwrap();
        assert_eq!(drives.len(), reference.len(), "{name}");
        for (actual, expected) in drives.iter().zip(reference) {
            assert_eq!(
                &actual.as_array().unwrap()[..3],
                &expected.as_array().unwrap()[..3],
                "{name}"
            );
            for field in [3, 4] {
                let difference =
                    actual[field].as_f64().unwrap() - expected[field].as_f64().unwrap();
                assert!(
                    difference.abs() <= 1e-12,
                    "{name}: {actual} versus {expected}"
                );
            }
        }
    }
}

#[test]
fn coupling_idle_fill_ignores_an_unused_drive_grid_but_checks_occupancy() {
    use cudaq_pulse::{CouplingPlacement, LineRole, system::cat_chain};
    use serde_json::{Value, json};

    #[kernel]
    fn short_pump(storage: i64, window: i64) -> BuildResult<()> {
        let storage = qudit(storage)?;
        let buffer = qudit(1)?;
        let mut line = coupling_line_with_placement(
            &[storage, buffer],
            CouplingPlacement {
                grid_cycles: 8,
                ..CouplingPlacement::default()
            },
        )?;
        let tone = coupling_tone(
            &line,
            CouplingPump {
                frequency_hz: 1e9,
                followers: [(0, 2), (1, -1)],
            },
        )?;
        drive_coupling_with_tone(&mut line, square(window / 2, 0.5)?, tone)
    }

    let fixture: Value =
        serde_json::from_str(include_str!("../../../tests/parity/cat_pump_idle.json")).unwrap();
    let target = cat_chain(2).unwrap().target().unwrap();
    let mut target: Value = serde_json::from_str(&target.canonical_json()).unwrap();
    let buffer = target["line_grids"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|line| line["qudit"] == 1 && line["role"] == "drive")
        .unwrap();
    buffer["grid_cycles"] = json!(32);
    let coupling = target["coupling_lines"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|line| line["qudits"] == json!([0, 1]))
        .unwrap();
    coupling["grid_cycles"] = json!(8);
    let target = Target::from_json(target.to_string()).unwrap();
    assert_eq!(
        target.line_grid(1, LineRole::Drive).unwrap().grid_cycles,
        32
    );

    let rule = IdleReplacement {
        threshold_cycles: 16,
        qudits: Some(&[0]),
        leading: true,
        trailing: true,
        fill: Some(&short_pump),
        ..IdleReplacement::default()
    };
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    for (name, busy) in [("available", false), ("busy", true)] {
        let host = cat_idle_host(&target, busy, false).unwrap();
        let scheduled = compile(&host, &options).unwrap().lower(&[]).unwrap();
        let result = scheduled.replace_idle(&target, &rule).unwrap();
        let [window] = result.windows.as_slice() else {
            panic!("{name}: expected one window, got {:?}", result.windows);
        };
        let reference = &fixture["companion_grid"][name];
        let status = if busy {
            IdleWindowStatus::OtherCarrierBusy(1)
        } else {
            IdleWindowStatus::Filled
        };
        assert_eq!(window.status, status, "{name}");
        assert_eq!(
            json!([[
                window.interval.start_cycles,
                window.interval.end_cycles,
                window.status == IdleWindowStatus::Filled,
                window.result(),
            ]]),
            reference["windows"],
            "{name}"
        );
        let detail = result.schedule.detail().unwrap();
        let mut drives: Vec<_> = detail
            .pulses
            .iter()
            .filter(|pulse| pulse.kind == PulseKind::Drive)
            .map(|pulse| {
                (
                    pulse.start_cycles,
                    pulse.duration_cycles,
                    detail.lines[pulse.line.unwrap()].role.as_str(),
                )
            })
            .collect();
        drives.sort_unstable();
        let reference: Vec<_> = reference["drives"]
            .as_array()
            .unwrap()
            .iter()
            .map(|pulse| {
                (
                    pulse[0].as_i64(),
                    pulse[1].as_i64(),
                    pulse[2].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(drives, reference, "{name}");
    }
}

#[test]
fn cat_pump_fill_rejects_a_non_cat_system_and_ineffective_pumps() {
    use cudaq_pulse::system::{LatticeTopology, cat_chain, pump_fill, transmon_lattice};

    let cat = cat_chain(2).unwrap();
    let transmon = transmon_lattice(2, LatticeTopology::Linear).unwrap();
    for (system, pump, expected) in [
        (&transmon, 1.0, "whose model is a CatModel"),
        (&cat, f64::NAN, "pump must be a finite number"),
        (&cat, 0.0, "g2 = 0 at pump 0"),
    ] {
        let error = pump_fill(system, pump).err().expect("an invalid Cat pump");
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[kernel]
fn reset_host(idle: i64, hold_readout: bool, sync_readout_inside: bool) -> BuildResult<()> {
    let q = qudit(0)?;
    let mut d = drive_line(&q)?;
    let mut busy = drive_line(&qudit(1)?)?;
    drive(&mut d, square(40, 0.1)?)?;
    drive(&mut busy, square(40, 0.1)?)?;
    if hold_readout {
        let mut probe = readout_line(&q)?;
        sync(&mut d, &mut busy, &mut probe)?;
        if sync_readout_inside {
            let first = idle / 2;
            drive(&mut busy, square(first, 0.01)?)?;
            sync(&mut busy, &mut probe)?;
            drive(&mut busy, square(idle - first, 0.01)?)?;
        } else {
            drive(&mut busy, square(idle, 0.01)?)?;
        }
        sync(&mut d, &mut busy, &mut probe)?;
        drive(&mut d, square(40, 0.05)?)?;
        sync(&mut d, &mut probe)?;
        readout(&mut probe, square(200, 0.05)?)?;
    } else {
        sync(&mut d, &mut busy)?;
        drive(&mut busy, square(idle, 0.01)?)?;
        sync(&mut d, &mut busy)?;
        drive(&mut d, square(40, 0.05)?)?;
    }
    Ok(())
}

#[kernel]
fn active_reset(carrier: i64, _duration: i64) -> BuildResult<()> {
    let q = qudit(carrier)?;
    let mut line = drive_line(&q)?;
    let mut probe = readout_line(&q)?;
    sync(&mut line, &mut probe)?;
    let outcome = readout(&mut probe, square(200, 0.05)?)?;
    sync(&mut line, &mut probe)?;
    if outcome {
        drive(&mut line, square(40, 0.2)?)?;
    }
    Ok(())
}

#[kernel]
fn read_only(carrier: i64, _duration: i64) -> BuildResult<()> {
    let q = qudit(carrier)?;
    let mut line = drive_line(&q)?;
    let mut probe = readout_line(&q)?;
    sync(&mut line, &mut probe)?;
    readout(&mut probe, square(200, 0.05)?)?;
    sync(&mut line, &mut probe)
}

#[kernel]
fn reset_host_authored_fetch(early: bool, late: bool) -> BuildResult<()> {
    let q = runtime_qudit(0)?;
    let mut line = drive_line(&q)?;
    let mut busy = drive_line(&runtime_qudit(1)?)?;
    if early {
        let _unused = readout_line(&q)?;
    }
    drive(&mut line, square(40, 0.1)?)?;
    drive(&mut busy, square(40, 0.1)?)?;
    sync(&mut line, &mut busy)?;
    drive(&mut busy, square(2000, 0.01)?)?;
    sync(&mut line, &mut busy)?;
    drive(&mut line, square(40, 0.05)?)?;
    if late {
        let mut probe = readout_line(&q)?;
        sync(&mut line, &mut probe)?;
        readout(&mut probe, square(200, 0.05)?)?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct ActiveResetReference {
    filled_window: ActiveResetWindow,
    short_window: ActiveResetWindow,
    busy_readout_window: ActiveResetWindow,
    authored_readout: AuthoredReadoutReference,
    controller_budget: ControllerBudgetReference,
    readout_only: ReadoutOnlyReference,
    pulses: Vec<(String, i64, i64, i64)>,
    branches: Vec<(Vec<i64>, f64)>,
}

#[derive(Deserialize)]
struct AuthoredReadoutReference {
    errors: BTreeMap<String, IdleFetchError>,
    unused: ActiveResetWindow,
}

#[derive(Deserialize)]
struct IdleFetchError {
    code: String,
    message: String,
}

#[derive(Deserialize)]
struct ControllerBudgetReference {
    system: serde_json::Value,
    window: ActiveResetWindow,
}

#[derive(Deserialize)]
struct ReadoutOnlyReference {
    window: ActiveResetWindow,
    readouts: Vec<(i64, i64, i64)>,
}

#[derive(Deserialize)]
struct ActiveResetWindow {
    qudit: i64,
    start_cycles: i64,
    end_cycles: i64,
    filled: bool,
    result: String,
}

impl ActiveResetWindow {
    fn assert_placement(&self, window: &IdleWindow) {
        assert_eq!(window.interval.qudit, self.qudit);
        assert_eq!(window.interval.start_cycles, self.start_cycles);
        assert_eq!(window.interval.end_cycles, self.end_cycles);
        assert_eq!(window.status == IdleWindowStatus::Filled, self.filled);
    }

    fn assert_matches(&self, window: &IdleWindow) {
        self.assert_placement(window);
        assert_eq!(window.result(), self.result);
    }
}

fn active_reset_reference() -> ActiveResetReference {
    serde_json::from_str(include_str!("../../../tests/parity/idle_active_reset.json")).unwrap()
}

#[test]
fn active_reset_idle_fill_matches_python_schedule_and_outcomes() {
    let expected = active_reset_reference();
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let kernel = reset_host(&target, 2000, true, false).unwrap();
    let plain = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
    let outcome = plain
        .replace_idle(
            &target,
            &IdleReplacement {
                threshold_cycles: 100,
                qudits: Some(&[0]),
                align: IdleAlign::Start,
                fill: Some(&active_reset),
                ..Default::default()
            },
        )
        .unwrap();
    let [window] = outcome.windows.as_slice() else {
        panic!("expected one held-readout idle window");
    };
    expected.filled_window.assert_matches(window);
    assert_eq!(window.status, IdleWindowStatus::Filled);
    assert_eq!(
        window.fill_start_cycles,
        Some(expected.filled_window.start_cycles)
    );
    let filled = outcome.schedule;
    assert_eq!(
        filled.duration_cycles().unwrap(),
        plain.duration_cycles().unwrap()
    );
    let mut pulses: Vec<_> = filled
        .detail()
        .unwrap()
        .pulses
        .iter()
        .map(|pulse| {
            let kind = match pulse.kind {
                PulseKind::Drive => "drive",
                PulseKind::Readout => "readout",
                PulseKind::Probe => panic!("unexpected acquisition probe"),
            };
            let start = pulse.start_cycles.unwrap();
            (
                kind.to_owned(),
                pulse.qudit.unwrap(),
                start,
                start + pulse.duration_cycles.unwrap(),
            )
        })
        .collect();
    pulses.sort();
    assert_eq!(pulses, expected.pulses);

    let result = simulate(
        &filled,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0, 1],
                level_counts: &[2, 2],
                drive_scale_rad_per_ns: &[FRAC_PI_4; 2],
                ..Default::default()
            },
            dt_ns: Some(0.25),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        result
            .measurements
            .iter()
            .map(|m| m.start_ns)
            .collect::<Vec<_>>(),
        [20.0, 1040.0]
    );
    let mut branches: Vec<_> = result
        .branches
        .iter()
        .map(|b| (&b.levels, b.probability))
        .collect();
    branches.sort_by_key(|(levels, _)| *levels);
    assert_eq!(branches.len(), expected.branches.len());
    for ((levels, probability), (expected_levels, expected_probability)) in
        branches.into_iter().zip(&expected.branches)
    {
        assert_eq!(levels, expected_levels);
        assert!((probability - expected_probability).abs() < 1e-6);
    }
}

#[test]
fn active_reset_leaves_short_windows_and_unavailable_readout_lines_alone() {
    let expected = active_reset_reference();
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    for (span, held, sync_inside, status, reference) in [
        (
            120,
            true,
            false,
            IdleWindowStatus::ReadoutDoesNotFit,
            Some(&expected.short_window),
        ),
        (
            2000,
            true,
            true,
            IdleWindowStatus::ReadoutUnavailable,
            Some(&expected.busy_readout_window),
        ),
        (
            2000,
            false, // The host does not acquire the readout line.
            false,
            IdleWindowStatus::ReadoutUnavailable,
            None,
        ),
    ] {
        let kernel = reset_host(&target, span, held, sync_inside).unwrap();
        let compiled = if held {
            compile_for_idle(&kernel, &options).unwrap()
        } else {
            compile(&kernel, &options).unwrap()
        };
        let plain = compiled.lower(&[]).unwrap();
        let outcome = plain
            .replace_idle(
                &target,
                &IdleReplacement {
                    threshold_cycles: 100,
                    qudits: Some(&[0]),
                    align: IdleAlign::Start,
                    fill: Some(&active_reset),
                    ..Default::default()
                },
            )
            .unwrap();
        let [window] = outcome.windows.as_slice() else {
            panic!("expected one unfilled idle window");
        };
        if let Some(reference) = reference {
            reference.assert_matches(window);
        }
        assert_eq!(window.status, status);
        assert_eq!(window.fill_start_cycles, None);
        assert_eq!(outcome.schedule.detail().unwrap(), plain.detail().unwrap());
    }
}

#[test]
fn authored_idle_fetch_diagnostics_distinguish_absent_late_and_unused_lines() {
    let expected = active_reset_reference().authored_readout;
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let rule = IdleReplacement {
        threshold_cycles: 100,
        qudits: Some(&[0]),
        align: IdleAlign::Start,
        fill: Some(&active_reset),
        ..Default::default()
    };
    for (late, case) in [(false, "absent"), (true, "late")] {
        let kernel = reset_host_authored_fetch(&target, false, late).unwrap();
        let plain = compile_for_idle(&kernel, &options)
            .unwrap()
            .lower_placed(&[], &[0, 1])
            .unwrap();
        let Err(IdleReplacementError::Compile(error)) = plain.replace_idle(&target, &rule) else {
            panic!("expected an authored readout fetch error, late = {late}");
        };
        assert_eq!(error.kind(), ErrorKind::Compilation);
        assert_eq!(
            error.error_code().map(ErrorCode::as_str),
            Some(expected.errors[case].code.as_str())
        );
        assert!(error.location().is_some());
        assert_eq!(error.to_string(), expected.errors[case].message);
    }

    let kernel = reset_host_authored_fetch(&target, true, false).unwrap();
    let plain = compile_for_idle(&kernel, &options)
        .unwrap()
        .lower_placed(&[], &[0, 1])
        .unwrap();
    let outcome = plain.replace_idle(&target, &rule).unwrap();
    let [window] = outcome.windows.as_slice() else {
        panic!("expected one unfilled idle window");
    };
    expected.unused.assert_matches(window);
    assert_eq!(window.status, IdleWindowStatus::ReadoutUnavailable);
    assert_eq!(window.fill_start_cycles, None);
    assert_eq!(outcome.schedule.detail().unwrap(), plain.detail().unwrap());
}

#[test]
fn reading_idle_fill_reports_the_controller_pulse_budget_refusal() {
    use cudaq_pulse::system::QuantumSystem;

    let expected = active_reset_reference().controller_budget;
    let target = QuantumSystem::from_dict(&expected.system)
        .unwrap()
        .target()
        .unwrap();
    let kernel = reset_host(&target, 2000, true, false).unwrap();
    let plain = compile_for_idle(
        &kernel,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let outcome = plain
        .replace_idle(
            &target,
            &IdleReplacement {
                threshold_cycles: 100,
                qudits: Some(&[0]),
                align: IdleAlign::Start,
                fill: Some(&active_reset),
                ..Default::default()
            },
        )
        .unwrap();
    let [window] = outcome.windows.as_slice() else {
        panic!("expected one refused reading fill");
    };
    expected.window.assert_placement(window);
    assert_eq!(window.status, IdleWindowStatus::ResetRefused);
    assert_eq!(window.fill_start_cycles, None);
    assert_eq!(outcome.schedule.detail().unwrap(), plain.detail().unwrap());
    let reason = "the program does not fit the control system";
    assert!(expected.window.result.ends_with(reason));
    assert_eq!(
        window.result(),
        format!("left alone: with active_reset() written in, {reason}")
    );
}

#[test]
fn synchronized_readout_only_idle_fill_matches_python() {
    let expected = active_reset_reference().readout_only;
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = reset_host(&target, 2000, true, false).unwrap();
    let plain = compile_for_idle(
        &kernel,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let outcome = plain
        .replace_idle(
            &target,
            &IdleReplacement {
                threshold_cycles: 100,
                qudits: Some(&[0]),
                align: IdleAlign::Start,
                fill: Some(&read_only),
                ..Default::default()
            },
        )
        .unwrap();
    let [window] = outcome.windows.as_slice() else {
        panic!("expected a single idle window");
    };
    expected.window.assert_matches(window);
    assert_eq!(window.fill_start_cycles, Some(expected.window.start_cycles));
    assert_eq!(
        outcome.schedule.duration_cycles().unwrap(),
        plain.duration_cycles().unwrap()
    );
    let detail = outcome.schedule.detail().unwrap();
    let readouts: Vec<_> = detail
        .pulses
        .iter()
        .filter(|pulse| pulse.kind == PulseKind::Readout)
        .map(|pulse| {
            let start = pulse.start_cycles.unwrap();
            (
                pulse.qudit.unwrap(),
                start,
                start + pulse.duration_cycles.unwrap(),
            )
        })
        .collect();
    assert_eq!(readouts, expected.readouts);
}

#[derive(Deserialize)]
struct Case {
    module: String,
    clock_ghz: f64,
    coherence: BTreeMap<i64, [f64; 2]>,
    rows: Vec<Row>,
    table: String,
}

#[test]
fn a_centered_idle_fill_keeps_authored_drives_in_place() {
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    #[kernel]
    fn idle_between_syncs() -> BuildResult<()> {
        let mut line = drive_line(&qudit(0)?)?;
        let mut neighbour = drive_line(&qudit(1)?)?;
        let pulse = square(20, 0.25)?;
        drive(&mut line, pulse)?;
        drive(&mut neighbour, pulse)?;
        sync(&mut line, &mut neighbour)?;
        drive(&mut neighbour, square(40, 0.25)?)?;
        sync(&mut line, &mut neighbour)?;
        drive(&mut line, pulse)
    }
    let kernel = idle_between_syncs(&target).unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    #[kernel]
    fn centered(carrier: i64, window: i64) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(window / 4, 0.5)?;
        drive(&mut line, pulse)
    }
    let rule = IdleReplacement {
        threshold_cycles: 40,
        qudits: Some(&[0]),
        fill: Some(&centered),
        ..Default::default()
    };
    let filled = scheduled.replace_idle(&target, &rule).unwrap();
    let [window] = filled.windows.as_slice() else {
        panic!("one filled idle window")
    };
    assert_eq!(
        (window.interval.start_cycles, window.interval.end_cycles),
        (20, 60)
    );
    assert_eq!(window.fill_start_cycles, Some(35));
    let drive_starts = |program: &Scheduled| {
        program
            .detail()
            .unwrap()
            .pulses
            .iter()
            .filter(|pulse| pulse.qudit == Some(0))
            .map(|pulse| pulse.start_cycles.unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(drive_starts(&scheduled), [0, 60]);
    assert_eq!(drive_starts(&filled.schedule), [0, 35, 60]);
    assert_eq!(filled.schedule.duration_cycles().unwrap(), 80);

    #[kernel]
    fn oversized(carrier: i64, window: i64) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(window + 20, 0.5)?;
        drive(&mut line, pulse)
    }
    let wrong_carrier: &IdleFill<'_> = &|target, _, window| centered(target, 1, window);
    let wrong_target: &IdleFill<'_> = &|_, carrier, window| {
        static OTHER: OnceLock<Target> = OnceLock::new();
        let other = OTHER.get_or_init(|| {
            Target::from_json(include_str!(
                "../../../tests/parity/targets/transmon_surface17.json"
            ))
            .unwrap()
        });
        centered(other, carrier, window)
    };
    for (fill, message) in [
        (
            wrong_carrier,
            "an idle fill must use its selected carrier's drive line",
        ),
        (wrong_target, "an idle fill must use its supplied target"),
        (&oversized, "the fill is longer than its idle interval"),
    ] {
        let result = scheduled.replace_idle(
            &target,
            &IdleReplacement {
                fill: Some(fill),
                ..rule
            },
        );
        assert!(
            matches!(result, Err(IdleReplacementError::InvalidFill(reason)) if reason == message)
        );
    }
    assert_eq!(drive_starts(&scheduled), [0, 60]);
}

#[derive(Deserialize)]
struct IdleFixture {
    rule_batches: Vec<IdleRuleBatch>,
    shared_gap_cases: Vec<SharedGapCase>,
    sync_cases: Vec<IdleSyncCase>,
    drive_lane_cases: Vec<DriveLaneCase>,
    retained_idle_fill_cases: Vec<RetainedIdleFillCase>,
}

#[derive(Deserialize)]
struct RetainedIdleFillCase {
    trips: i64,
    schedule: Option<String>,
    #[serde(default)]
    wait_only: bool,
    period: i64,
    window: (i64, i64, i64, usize, String),
    plain_drives: Vec<(i64, i64, i64)>,
    filled_drives: Vec<(i64, i64, i64)>,
    duration_cycles: i64,
}

#[derive(Deserialize)]
struct DriveLaneCase {
    lanes: i64,
    target: serde_json::Value,
    windows: Vec<(i64, i64, i64, bool, String)>,
    plain_pulses: Vec<(i64, i64, i64)>,
    pulses: Vec<(i64, i64, i64)>,
    duration_cycles: i64,
}

#[derive(Deserialize)]
struct IdleRuleBatch {
    second_threshold: i64,
    windows: Vec<(i64, i64, i64, bool)>,
    pulses: Vec<(i64, i64, i64)>,
    duration_cycles: i64,
}

#[derive(Deserialize)]
struct SharedGapCase {
    busy_neighbour: bool,
    competing_fill: bool,
    windows: Vec<(i64, i64, i64, bool, String)>,
    pulses: Vec<(i64, i64, i64)>,
    duration_cycles: i64,
}

#[derive(Deserialize)]
struct IdleSyncCase {
    edge: String,
    fill: String,
    threshold: i64,
    enabled: bool,
    windows: Vec<(i64, i64, String)>,
    display: Vec<String>,
    pulses: Vec<(i64, i64, i64)>,
}

fn drive_times(schedule: &Scheduled) -> Vec<(i64, i64, i64)> {
    let mut pulses: Vec<_> = schedule
        .detail()
        .unwrap()
        .pulses
        .iter()
        .map(|pulse| {
            (
                pulse.qudit.unwrap(),
                pulse.start_cycles.unwrap(),
                pulse.duration_cycles.unwrap(),
            )
        })
        .collect();
    pulses.sort_unstable();
    pulses
}

#[test]
fn plain_idle_fill_respects_resource_constrained_drive_lanes_like_python() {
    #[kernel]
    fn two_lines() -> BuildResult<()> {
        let mut a = drive_line(&qudit(0)?)?;
        let mut b = drive_line(&qudit(1)?)?;
        drive(&mut a, square(40, 0.1)?)?;
        drive(&mut b, square(400, 0.1)?)?;
        sync(&mut a, &mut b)?;
        drive(&mut a, square(40, 0.1)?)
    }

    #[kernel]
    fn pi(carrier: i64, _window: i64) -> BuildResult<()> {
        let mut line = drive_line(&qudit(carrier)?)?;
        drive(&mut line, gaussian(40, 0.2, 10)?)
    }

    let fixture: IdleFixture =
        serde_json::from_str(include_str!("../../../tests/parity/idle_replacement.json")).unwrap();
    for case in fixture.drive_lane_cases {
        let target = Target::from_json(case.target.to_string()).unwrap();
        let options = CompileOptions {
            schedule: Schedule::AlapRcp,
            ..CompileOptions::default()
        };
        let base = compile_for_idle(&two_lines(&target).unwrap(), &options)
            .unwrap()
            .lower(&[])
            .unwrap();
        assert_eq!(drive_times(&base), case.plain_pulses);
        let rule = IdleReplacement {
            threshold_cycles: 100,
            leading: true,
            fill: Some(&pi),
            ..IdleReplacement::default()
        };
        let outcome = base.replace_idle(&target, &rule).unwrap();
        let [window] = outcome.windows.as_slice() else {
            panic!("expected one window for {} drive lanes", case.lanes);
        };
        let expected_status = match case.lanes {
            1 => IdleWindowStatus::DriveLaneConflict,
            2 => IdleWindowStatus::Filled,
            lanes => panic!("unexpected drive lane count {lanes}"),
        };
        assert_eq!(window.status, expected_status);
        assert_eq!(
            [(
                window.interval.qudit,
                window.interval.start_cycles,
                window.interval.end_cycles,
                window.status == IdleWindowStatus::Filled,
                window.result(),
            )],
            case.windows.as_slice(),
        );
        assert_eq!(drive_times(&outcome.schedule), case.pulses);
        assert_eq!(
            outcome.schedule.duration_cycles().unwrap(),
            case.duration_cycles
        );
    }
}

#[test]
fn disjoint_idle_rules_match_python_in_one_schedule() {
    let fixture: IdleFixture =
        serde_json::from_str(include_str!("../../../tests/parity/idle_replacement.json")).unwrap();
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    #[kernel]
    fn between_drives() -> BuildResult<()> {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let c = qudit(2)?;
        let mut a = drive_line(&a)?;
        let mut b = drive_line(&b)?;
        let mut c = drive_line(&c)?;
        let pulse = square(40, 0.1)?;
        drive(&mut a, pulse)?;
        drive(&mut b, pulse)?;
        drive(&mut c, pulse)?;
        sync(&mut a, &mut b, &mut c)?;
        let busy = square(160, 0.1)?;
        drive(&mut c, busy)?;
        sync(&mut a, &mut b, &mut c)?;
        drive(&mut a, pulse)?;
        drive(&mut b, pulse)
    }
    let kernel = between_drives(&target).unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();

    #[kernel]
    fn fill(carrier: i64, duration: i64, amplitude: f64) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(duration, amplitude)?;
        drive(&mut line, pulse)
    }
    let early = IdleReplacement {
        threshold_cycles: 160,
        qudits: Some(&[0]),
        align: IdleAlign::Start,
        fill: Some(&|target, carrier, _| fill(target, carrier, 40, 0.2)),
        ..Default::default()
    };
    let late = IdleReplacement {
        qudits: Some(&[1]),
        align: IdleAlign::End,
        fill: Some(&|target, carrier, _| fill(target, carrier, 80, 0.3)),
        ..Default::default()
    };

    for reference in fixture.rule_batches {
        let late = IdleReplacement {
            threshold_cycles: reference.second_threshold,
            ..late
        };
        let filled = scheduled
            .replace_idle_rules(&target, &[late, early])
            .unwrap();
        let windows: Vec<_> = filled
            .windows
            .iter()
            .map(|window| {
                (
                    window.interval.qudit,
                    window.interval.start_cycles,
                    window.interval.end_cycles,
                    window.fill_start_cycles.is_some(),
                )
            })
            .collect();
        assert_eq!(windows, reference.windows);
        assert_eq!(drive_times(&filled.schedule), reference.pulses);
        assert_eq!(
            filled.schedule.duration_cycles().unwrap(),
            reference.duration_cycles
        );
    }

    let unnamed = IdleReplacement {
        qudits: None,
        ..late
    };
    let inspect = IdleReplacement { fill: None, ..late };
    for invalid in [
        &[][..],
        &[early, early],
        &[early, unnamed],
        &[early, inspect],
    ] {
        assert!(scheduled.replace_idle_rules(&target, invalid).is_err());
    }
}

#[test]
fn idle_fill_on_a_second_drive_matches_python_and_preserves_busy_lines() {
    let fixture: IdleFixture =
        serde_json::from_str(include_str!("../../../tests/parity/idle_replacement.json")).unwrap();
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    #[kernel]
    fn shared_gap(busy_neighbour: bool) -> BuildResult<()> {
        let mut a = drive_line(&qudit(0)?)?;
        let mut b = drive_line(&qudit(1)?)?;
        let mut c = drive_line(&qudit(2)?)?;
        let edge = square(40, 0.1)?;
        drive(&mut a, edge)?;
        drive(&mut b, edge)?;
        drive(&mut c, edge)?;
        sync(&mut a, &mut b, &mut c)?;
        if busy_neighbour {
            drive(&mut b, square(80, 0.1)?)?;
        }
        drive(&mut c, square(160, 0.1)?)?;
        sync(&mut a, &mut b, &mut c)?;
        drive(&mut a, edge)?;
        drive(&mut b, edge)
    }
    #[kernel]
    fn hold(carrier: i64, window: i64) -> BuildResult<()> {
        let mut anchor = drive_line(&qudit(carrier)?)?;
        let mut neighbour = drive_line(&qudit(1)?)?;
        drive(&mut anchor, square(window, 0.05)?)?;
        drive(&mut neighbour, square(window, 0.2)?)
    }
    #[kernel]
    fn hold_one_line(carrier: i64, _window: i64) -> BuildResult<()> {
        let mut line = drive_line(&qudit(carrier)?)?;
        drive(&mut line, square(80, 0.3)?)
    }

    let rule = IdleReplacement {
        threshold_cycles: 160,
        qudits: Some(&[0]),
        fill: Some(&hold),
        ..Default::default()
    };
    for reference in fixture.shared_gap_cases {
        let original = shared_gap(&target, reference.busy_neighbour).unwrap();
        let original = compile(&original, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let filled = if reference.competing_fill {
            let competing = IdleReplacement {
                qudits: Some(&[1]),
                fill: Some(&hold_one_line),
                ..rule
            };
            original.replace_idle_rules(&target, &[rule, competing])
        } else {
            original.replace_idle(&target, &rule)
        }
        .unwrap();
        let status = if reference.busy_neighbour {
            IdleWindowStatus::OtherCarrierBusy(1)
        } else {
            IdleWindowStatus::Filled
        };
        assert_eq!(filled.windows[0].status, status);
        if reference.competing_fill {
            assert_eq!(
                filled.windows[1].status,
                IdleWindowStatus::ConflictingFill(1)
            );
        }
        let windows: Vec<_> = filled
            .windows
            .iter()
            .map(|window| {
                (
                    window.interval.qudit,
                    window.interval.start_cycles,
                    window.interval.end_cycles,
                    window.status == IdleWindowStatus::Filled,
                    window.result(),
                )
            })
            .collect();
        assert_eq!(windows, reference.windows);
        assert_eq!(drive_times(&filled.schedule), reference.pulses);
        assert_eq!(
            filled.schedule.duration_cycles().unwrap(),
            reference.duration_cycles
        );
    }
}

#[test]
fn idle_windows_report_the_rust_site_that_ends_them() {
    #[kernel]
    fn idle_before_sync() {
        let mut line = drive_line(&qudit(0)?)?;
        let mut other = drive_line(&qudit(1)?)?;
        drive(&mut line, square(40, 0.1)?)?;
        drive(&mut other, square(40, 0.1)?)?;
        sync(&mut line, &mut other)?;
        drive(&mut other, square(80, 0.1)?)?;
        sync(&mut line, &mut other)?;
        drive(&mut line, square(40, 0.2)?)?;
    }

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = idle_before_sync(&target).unwrap();
    let options = CompileOptions::default();
    let authored = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
    let annotated = compile_for_idle(&kernel, &options)
        .unwrap()
        .lower(&[])
        .unwrap();
    let rule = IdleReplacement {
        threshold_cycles: 80,
        qudits: Some(&[0]),
        ..Default::default()
    };
    let original = authored.replace_idle(&target, &rule).unwrap();
    let reported = annotated.replace_idle(&target, &rule).unwrap();
    assert_eq!(original.windows.len(), 1);
    assert_eq!(reported.windows.len(), 1);
    let window = reported.windows[0];
    assert_eq!(window.interval, original.windows[0].interval);
    assert_eq!(window.cycles(), 80);
    assert_eq!(window.status, original.windows[0].status);
    let before = window.before.unwrap();
    assert_eq!(before.operation, "sync");
    let location = before.location.expect("source location for authored sync");
    assert!(location.file().ends_with("exposure.rs"), "{location}");
    let boundary = format!("sync() at line {} of idle_before_sync()", location.line());
    assert_eq!(before.to_string(), boundary);
    assert_eq!(window.rounds(), 1);
    assert_eq!(window.result(), "not filled: the rule has no fill");
    let width = boundary.len();
    assert_eq!(
        reported.window_report().to_string(),
        format!(
            "qudit  start  end  cycles  rounds  {:<width$}  result\n    0     40  120      80       1  {boundary}  not filled: the rule has no fill",
            "before",
        )
    );
    assert!(original.windows[0].before.unwrap().location.is_none());
    assert_eq!(
        drive_times(&reported.schedule),
        drive_times(&original.schedule)
    );
}

#[kernel]
fn retained_plain_drives(trips: i64) {
    let mut line = drive_line(&qudit(0)?)?;
    let mut other = drive_line(&qudit(1)?)?;
    repeat(0..trips, LoopMode::Recorded, {
        drive(&mut line, square(40, 0.1)?)?;
        sync(&mut line, &mut other)?;
        drive(&mut other, square(80, 0.2)?)?;
        sync(&mut line, &mut other)?;
    })?;
    drive(&mut line, square(40, 0.2)?)?;
}

#[test]
fn retained_idle_windows_report_every_round_without_expansion() {
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let policy = CompileOptions::default();
    let rule = IdleReplacement {
        threshold_cycles: 80,
        qudits: Some(&[0]),
        ..Default::default()
    };
    for trips in [3, 1_000, 1_000_000_000] {
        let compiled =
            compile_for_idle(&retained_plain_drives(&target, trips).unwrap(), &policy).unwrap();
        let schedule = compiled.lower(&[]).unwrap();
        let report = schedule.replace_idle(&target, &rule).unwrap();
        let [window] = report.windows.as_slice() else {
            panic!("expected one repeated window: {:?}", report.windows);
        };
        assert_eq!(window.interval.start_cycles, 40);
        assert_eq!(window.interval.end_cycles, 120);
        assert_eq!(window.rounds(), trips as usize);
        assert_eq!(window.before.unwrap().operation, "sync");
        assert!(window.before.unwrap().location.is_some());
        assert_eq!(window.result(), "not filled: the rule has no fill");
        assert_eq!(schedule.duration_cycles().unwrap(), 120 * trips + 40);
    }
}

#[kernel]
fn wait_only(carrier: i64, duration: i64) -> BuildResult<()> {
    let qudit = qudit(carrier)?;
    let mut line = drive_line(&qudit)?;
    wait(&mut line, duration)
}

#[test]
fn retained_idle_fills_keep_each_round_compact_and_match_python() {
    use cudaq_pulse::EventKind;

    #[kernel]
    fn early(carrier: i64, _cycles: i64) -> BuildResult<()> {
        let mut output = drive_line(&qudit(carrier)?)?;
        drive(&mut output, square(40, 0.2)?)
    }

    let fixture: IdleFixture =
        serde_json::from_str(include_str!("../../../tests/parity/idle_replacement.json")).unwrap();
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let one_lane = fixture
        .drive_lane_cases
        .iter()
        .find(|case| case.lanes == 1)
        .unwrap();
    let one_lane_target = Target::from_json(one_lane.target.to_string()).unwrap();
    for expected in fixture.retained_idle_fill_cases {
        let target = if expected.wait_only {
            &one_lane_target
        } else {
            &target
        };
        let rule = IdleReplacement {
            threshold_cycles: 80,
            qudits: Some(&[0]),
            align: IdleAlign::Center,
            fill: if expected.wait_only {
                Some(&wait_only)
            } else {
                Some(&early)
            },
            ..Default::default()
        };
        let schedule = match expected.schedule.as_deref() {
            None => Schedule::Alap,
            Some("rcp") => Schedule::Rcp,
            Some("alap_rcp") => Schedule::AlapRcp,
            Some(policy) => panic!("unexpected retained idle fixture policy {policy}"),
        };
        let options = CompileOptions {
            schedule,
            ..CompileOptions::default()
        };
        let compiled = compile_for_idle(
            &retained_plain_drives(target, expected.trips).unwrap(),
            &options,
        )
        .unwrap();
        let before = compiled.lower(&[]).unwrap();
        let outcome = before.replace_idle(target, &rule).unwrap();
        let [window] = outcome.windows.as_slice() else {
            panic!("expected one repeated window: {:?}", outcome.windows);
        };
        assert_eq!(
            (
                window.interval.qudit,
                window.interval.start_cycles,
                window.interval.end_cycles,
                window.rounds(),
                window.result(),
            ),
            expected.window,
        );
        let (status, start) = if expected.wait_only {
            (IdleWindowStatus::EmptyFill, None)
        } else {
            (IdleWindowStatus::Filled, Some(60))
        };
        assert_eq!(window.status, status);
        assert_eq!(window.fill_start_cycles, start);
        assert_eq!(before.duration_cycles().unwrap(), expected.duration_cycles);
        assert_eq!(
            outcome.schedule.duration_cycles().unwrap(),
            expected.duration_cycles
        );

        let drive_times = |schedule: &Scheduled| {
            let table = schedule.events(-1).unwrap();
            let root = table.root_events();
            assert_eq!(
                root[0].kind,
                EventKind::Loop {
                    trips: expected.trips
                }
            );
            assert_eq!(root.len(), root[0].subtree_end + 1);
            let tail = &root[root[0].subtree_end];
            assert_eq!(tail.start(), Some(expected.duration_cycles - 40));
            assert_eq!(tail.duration_cycles(), Some(40));
            root[1..root[0].subtree_end]
                .iter()
                .filter(|event| event.operation() == Some("drive"))
                .map(|event| {
                    assert_eq!(event.shifts, [Some(expected.period)]);
                    (
                        event.qudit().unwrap(),
                        event.start().unwrap(),
                        event.duration_cycles().unwrap(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(drive_times(&before), expected.plain_drives);
        assert_eq!(drive_times(&outcome.schedule), expected.filled_drives);
    }
}

#[test]
fn idle_sync_windows_and_statuses_match_python() {
    let fixture: IdleFixture =
        serde_json::from_str(include_str!("../../../tests/parity/idle_replacement.json")).unwrap();
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    #[kernel]
    fn early(carrier: i64, _window: i64) -> BuildResult<()> {
        let qudit = qudit(carrier)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(40, 0.2)?;
        drive(&mut line, pulse)
    }
    #[kernel]
    fn idle_at_syncs(leading: bool, trailing: bool) -> BuildResult<()> {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let mut a = drive_line(&a)?;
        let mut b = drive_line(&b)?;
        let short = square(40, 0.1)?;
        let busy = square(80, 0.1)?;
        if !leading {
            drive(&mut a, short)?;
            drive(&mut b, short)?;
            sync(&mut a, &mut b)?;
        }
        repeat(0..2, LoopMode::Expanded, {
            drive(&mut b, busy)?;
            sync(&mut a, &mut b)?;
        })?;
        if !trailing {
            drive(&mut a, short)?;
        }
        Ok(())
    }
    for case in fixture.sync_cases {
        let leading = case.edge == "leading";
        let trailing = case.edge == "trailing";
        let kernel = idle_at_syncs(&target, leading, trailing).unwrap();
        let host = compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap();
        let filled = host
            .replace_idle(
                &target,
                &IdleReplacement {
                    threshold_cycles: case.threshold,
                    qudits: Some(&[0]),
                    leading: leading && case.enabled,
                    trailing: trailing && case.enabled,
                    fill: match case.fill.as_str() {
                        "drive" => Some(&early),
                        "wait" => Some(&wait_only),
                        "none" => None,
                        fill => panic!("unexpected fill {fill}"),
                    },
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(filled.windows.len(), case.windows.len());
        assert_eq!(
            filled
                .windows
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            case.display
        );
        for (window, (start, end, result)) in filled.windows.iter().zip(&case.windows) {
            let status = if result.starts_with("filled by") {
                IdleWindowStatus::Filled
            } else if result.contains("first operation") {
                IdleWindowStatus::Leading
            } else if result.contains("last operation") {
                IdleWindowStatus::Trailing
            } else if result.contains("plays no pulse") {
                IdleWindowStatus::EmptyFill
            } else {
                assert_eq!(result, "not filled: the rule has no fill");
                IdleWindowStatus::NoFill
            };
            assert_eq!(window.interval.qudit, 0);
            assert_eq!(window.interval.start_cycles, *start);
            assert_eq!(window.interval.end_cycles, *end);
            assert_eq!(window.status, status);
            assert_eq!(&window.result(), result);
        }
        assert_eq!(drive_times(&filled.schedule), case.pulses);
        assert_eq!(
            filled.schedule.duration_cycles().unwrap(),
            host.duration_cycles().unwrap()
        );
    }
}

#[derive(Deserialize)]
struct Row {
    qudit: i64,
    #[serde(rename = "loop")]
    loop_index: Option<usize>,
    rounds: i64,
    cycles: i64,
    drive_cycles: i64,
    readout_cycles: i64,
    idle_cycles: i64,
    coupling_cycles: i64,
    exact: bool,
    decay: f64,
    dephasing: f64,
}

#[test]
fn scheduled_exposure_matches_python_without_expanding_loops() {
    let cases: BTreeMap<String, Case> =
        serde_json::from_str(include_str!("../../../tests/parity/exposure.json")).unwrap();
    for (name, case) in cases {
        let module = Module::read(case.module.as_bytes(), &ReadOptions::default()).unwrap();
        let tree = module
            .site_tree()
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let times = case
            .coherence
            .into_iter()
            .map(|(qudit, [t1_us, t2_star_us])| (qudit, CoherenceTimes { t1_us, t2_star_us }))
            .collect();
        let exposure = Exposure::from_sites(&tree, case.clock_ghz, &times)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(exposure.rows().len(), case.rows.len(), "{name}");
        for (observed, expected) in exposure.rows().iter().zip(&case.rows) {
            assert_eq!(
                (
                    observed.qudit,
                    observed.loop_index,
                    observed.rounds,
                    observed.cycles
                ),
                (
                    expected.qudit,
                    expected.loop_index,
                    expected.rounds,
                    expected.cycles
                ),
                "{name}",
            );
            assert_eq!(
                (
                    observed.drive_cycles,
                    observed.readout_cycles,
                    observed.coupling_cycles,
                    observed.idle_cycles,
                    observed.exact
                ),
                (
                    expected.drive_cycles,
                    expected.readout_cycles,
                    expected.coupling_cycles,
                    expected.idle_cycles,
                    expected.exact
                ),
                "{name}",
            );
            assert!((observed.decay - expected.decay).abs() < 1e-12, "{name}");
            assert!(
                (observed.dephasing - expected.dephasing).abs() < 1e-12,
                "{name}"
            );
        }
        assert_eq!(exposure.to_string(), case.table, "{name}");
    }
}

#[test]
fn scheduled_exposure_reads_the_current_compiled_module() {
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    #[kernel]
    fn exposure_example() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let pulse = square(20, 0.25)?;
        drive(&mut line, pulse)?;
        wait(&mut line, 40)
    }
    let kernel = exposure_example(&target).unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let report = scheduled.exposure(&BTreeMap::new()).unwrap();
    let [row] = report.rows() else {
        panic!("one drive line")
    };
    assert_eq!((row.qudit, row.drive_cycles, row.idle_cycles), (0, 20, 40));
    let intervals = scheduled.flat_idle_intervals(40, Some(&[0])).unwrap();
    let [interval] = intervals.as_slice() else {
        panic!("one trailing interval")
    };
    assert_eq!(
        (interval.qudit, interval.start_cycles, interval.end_cycles),
        (0, 20, 60)
    );
    assert!(
        scheduled
            .flat_idle_intervals(41, Some(&[0]))
            .unwrap()
            .is_empty()
    );
    let rule = IdleReplacement {
        threshold_cycles: 40,
        leading: true,
        trailing: true,
        ..Default::default()
    };
    let outcome = scheduled.replace_idle(&target, &rule).unwrap();
    assert!(outcome.windows.is_empty(), "{:?}", outcome.windows);
    assert_eq!(outcome.window_report().to_string(), "no idle windows");
}
