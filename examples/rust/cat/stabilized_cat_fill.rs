// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, IdleReplacement, IdleWindowStatus, NS, Schedule, Scheduled,
    Target, compile, kernel,
    simulation::CpuProgramOptions,
    system::{QuantumSystem, cat_chain, pump_fill},
};
use cudaq_pulse_examples::ExampleResult;
use serde::Deserialize;
use serde_json::json;

use super::{HOLD_NS, check_matrix, close, record_hold, stabilized_cat_simulation::evolve_storage};

const PAIRS: [[i64; 2]; 2] = [[0, 1], [2, 3]];

#[derive(Deserialize)]
pub(super) struct Reference {
    levels: [i64; 4],
    frequency_hz: [f64; 4],
    anharmonicity_hz: [f64; 4],
    t1_ns: [f64; 4],
    t2_ns: [f64; 4],
    thermal: [f64; 4],
    drive_scale: [f64; 4],
    windows: Vec<PlacedWindow>,
    left: ProductReference,
    kept: ProductReference,
}

#[derive(Deserialize)]
struct ProductReference {
    dims: [usize; 2],
    times_ns: [f64; 2],
    storage_densities: [Vec<[f64; 2]>; 2],
    code_densities: [[[f64; 2]; 4]; 2],
    leakages: [f64; 2],
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
struct PlacedWindow {
    storage: i64,
    start: i64,
    end: i64,
}

impl Reference {
    fn pump_hz(&self, [storage, buffer]: [i64; 2]) -> f64 {
        2.0 * self.frequency_hz[storage as usize] - self.frequency_hz[buffer as usize]
    }

    fn physics(&self) -> CpuProgramOptions<'_> {
        CpuProgramOptions {
            level_counts: &self.levels,
            qudit_frequency_hz: &self.frequency_hz,
            anharmonicity_hz: &self.anharmonicity_hz,
            t1_ns: &self.t1_ns,
            t2_ns: &self.t2_ns,
            thermal_populations: &self.thermal,
            drive_scale_rad_per_ns: &self.drive_scale,
            ..Default::default()
        }
    }
}

#[kernel]
fn in_turn(
    reference: &Reference,
    buffer_amplitude: f64,
    first_hold: i64,
    extra_hold: i64,
) -> BuildResult<()> {
    let [first, second] = PAIRS;
    let first_storage = qudit(first[0])?;
    let second_storage = qudit(second[0])?;
    let mut first_drive = drive_line(&first_storage)?;
    let mut second_drive = drive_line(&second_storage)?;
    for pair in PAIRS {
        inline(record_hold(
            pair,
            reference.pump_hz(pair),
            first_hold.into(),
            [1.0.into(), buffer_amplitude.into()],
        ))?;
    }
    sync(&mut first_drive, &mut second_drive)?;
    inline(record_hold(
        second,
        reference.pump_hz(second),
        extra_hold.into(),
        [1.0.into(), buffer_amplitude.into()],
    ))?;
    sync(&mut first_drive, &mut second_drive)
}

fn schedule_in_turn(
    target: &Target,
    reference: &Reference,
    buffer_amplitude: f64,
) -> ExampleResult<Scheduled> {
    let first_hold = (HOLD_NS * target.clock_ghz()).round() as i64;
    let extra_hold = 2 * first_hold;
    let kernel = in_turn(target, reference, buffer_amplitude, first_hold, extra_hold)?;
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    Ok(compile(&kernel, &options)?.lower(&[])?)
}

fn verify_product(
    program: &Scheduled,
    target: &Target,
    reference: &Reference,
    expected: &ProductReference,
    gain_hz: f64,
    photons: f64,
) -> ExampleResult<[f64; 2]> {
    assert_eq!(
        [0.0, program.duration()?.as_nanoseconds()],
        expected.times_ns
    );
    let mut leakage = [0.0; 2];
    for (index, pair) in PAIRS.into_iter().enumerate() {
        let result = evolve_storage(target, program, reference.physics(), pair, gain_hz)?;
        assert_eq!(result.dims, [expected.dims[index]]);
        check_matrix(
            result.density.density().iter().copied(),
            &expected.storage_densities[index],
            1e-5,
        );
        let state = result.cat_code_state(pair[0], photons)?;
        check_matrix(
            state.density_matrix.into_iter().flatten(),
            &expected.code_densities[index],
            1e-5,
        );
        close(state.leakage, expected.leakages[index], 1e-5);
        leakage[index] = state.leakage;
    }
    Ok(leakage)
}

pub(super) fn verify(
    reference: &Reference,
    amplitude: f64,
    gain_hz: f64,
    photons: f64,
) -> ExampleResult {
    let mut description = cat_chain(2)?.as_dict();
    let model = &mut description["model"];
    model["photons"] = json!(photons);
    model["buffer"] = json!("eliminated");
    for (carrier, levels) in reference.levels.iter().enumerate() {
        model["levels"][carrier.to_string()] = json!(levels);
    }
    let system = QuantumSystem::from_dict(&description)?;
    let target = system.target()?;
    let left = schedule_in_turn(&target, reference, amplitude)?;
    let fill = pump_fill(&system, 1.0)?;
    let rule = IdleReplacement {
        threshold_cycles: NS.checked_scale(100.0)?.to_cycles(target.clock_ghz())?,
        qudits: Some(&[PAIRS[0][0]]),
        leading: true,
        trailing: true,
        fill: Some(fill.as_ref()),
        ..IdleReplacement::default()
    };
    let kept = left.replace_idle(&target, &rule)?;
    let placed: Vec<_> = kept
        .windows
        .iter()
        .map(|window| {
            assert_eq!(window.status, IdleWindowStatus::Filled);
            PlacedWindow {
                storage: window.interval.qudit,
                start: window.interval.start_cycles,
                end: window.interval.end_cycles,
            }
        })
        .collect();
    assert_eq!(placed, reference.windows);
    let left_leakage =
        verify_product(&left, &target, reference, &reference.left, gain_hz, photons)?;
    let kept_leakage = verify_product(
        &kept.schedule,
        &target,
        reference,
        &reference.kept,
        gain_hz,
        photons,
    )?;
    println!(
        "Independent storage evolution: C0 leakage {:.4} left alone, {:.4} with pump_fill",
        left_leakage[0], kept_leakage[0]
    );
    Ok(())
}
