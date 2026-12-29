// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, NS, Param, SweepResult, Target, compile, kernel,
    simulation::{CpuProgramOptions, SimOptions, simulate_sweep},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    amplitudes: Vec<f64>,
    detunings_hz: Vec<f64>,
    dt_ns: f64,
    anharmonicity_hz: f64,
    t1_ns: f64,
    t2_ns: f64,
    thermal_population: f64,
    drive_scale_rad_per_ns: f64,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    levels: i64,
    density: Vec<Vec<[f64; 2]>>,
}

#[test]
fn scheduled_rabi_chevron_matches_python() {
    let target = Target::from_json(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/targets/transmon_surface17.json"
    )))
    .unwrap();
    let fixture: Fixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/simulation_chevron.json"
    )))
    .unwrap();
    #[kernel]
    fn chevron() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let detuning = Param::<f64>::new(1, "detuning_hz");
        shift_frequency(line.tone(), &detuning)?;
        let wave = gaussian(NS.checked_scale(32.0)?, &amplitude, NS.checked_scale(8.0)?)?;
        drive(&mut line, wave)
    }
    let kernel = chevron(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let shape = [fixture.amplitudes.len(), fixture.detunings_hz.len()];
    assert!(SweepResult::from_members(Vec::new(), &shape).is_err());

    for case in fixture.cases {
        let arguments = fixture.amplitudes.iter().flat_map(|&amplitude| {
            fixture
                .detunings_hz
                .iter()
                .map(move |&hz| [Argument::Float(amplitude), Argument::Float(hz)])
        });
        let sweep = simulate_sweep(
            &compiled,
            &shape,
            arguments,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0],
                    level_counts: &[case.levels],
                    anharmonicity_hz: &[fixture.anharmonicity_hz],
                    t1_ns: &[fixture.t1_ns],
                    t2_ns: &[fixture.t2_ns],
                    thermal_populations: &[fixture.thermal_population],
                    drive_scale_rad_per_ns: &[fixture.drive_scale_rad_per_ns],
                    ..CpuProgramOptions::default()
                },
                dt_ns: Some(fixture.dt_ns),
                ..SimOptions::default()
            },
        )
        .unwrap();
        assert_eq!(sweep.shape(), shape);
        let shape = [shape[1], shape[0]];
        let reshaped = SweepResult::from_members(sweep.members().to_vec(), &shape).unwrap();
        assert_eq!(reshaped.shape(), shape);
        assert_eq!(reshaped.get(&[1, 0]), sweep.members().get(shape[1]));
        assert_eq!(reshaped.members().len(), case.density.len());
        for (index, (actual, expected)) in reshaped.members().iter().zip(case.density).enumerate() {
            let actual = actual.density.density();
            assert_eq!(actual.len(), expected.len());
            for (cell, (actual, [real, imag])) in actual.iter().zip(expected).enumerate() {
                let error = (actual.real - real).hypot(actual.imaginary - imag);
                assert!(
                    error <= 1e-9,
                    "{} levels, member {index}, cell {cell}: {actual:?} != [{real}, {imag}]",
                    case.levels,
                );
            }
        }
    }
}
