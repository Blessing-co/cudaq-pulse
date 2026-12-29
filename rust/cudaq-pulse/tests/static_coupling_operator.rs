// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, CouplingPump, Error, Param, SimOptions, compile, kernel,
    simulation::{Complex64, CpuProgramOptions, simulate, simulate_sweep},
    system::{CouplingControlSamples, QuantumSystem, SystemError},
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Case {
    name: String,
    definition: Value,
    frequencies: [f64; 2],
    levels: [i64; 2],
    lowerings: [Vec<[f64; 2]>; 2],
    operator: Vec<[f64; 2]>,
    initial: Vec<[f64; 2]>,
    density: Vec<[f64; 2]>,
}

#[derive(Deserialize)]
struct ControlledCases {
    definition: Value,
    levels: [i64; 2],
    initial: Vec<[f64; 2]>,
    cases: std::collections::BTreeMap<String, Vec<[f64; 2]>>,
}

#[derive(Deserialize)]
struct ArbitraryControl {
    definition: Value,
    window_ns: f64,
    initial: Vec<[f64; 2]>,
    cases: std::collections::BTreeMap<String, ArbitraryCase>,
}

#[derive(Deserialize)]
struct ArbitraryCase {
    density: Vec<[f64; 2]>,
    calls: Vec<(String, usize, f64, f64)>,
}

#[derive(Deserialize)]
struct InferredPump {
    definition: Value,
    alternate: Value,
    frequency_hz: f64,
    followers: [(i64, i64); 2],
    compile_shape: [[usize; 2]; 1],
    alternate_shape: [[usize; 2]; 1],
    initial: Vec<[f64; 2]>,
    levels: [i64; 2],
    end_ns: f64,
    density: Vec<[f64; 2]>,
}

#[kernel]
fn idle_pair() -> BuildResult<()> {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let mut first = drive_line(&a)?;
    let mut second = drive_line(&b)?;
    wait(&mut first, 40)?;
    wait(&mut second, 40)
}

#[kernel]
fn idle_first() -> BuildResult<()> {
    let a = qudit(0)?;
    let mut first = drive_line(&a)?;
    wait(&mut first, 40)
}

#[kernel]
fn controlled_baseband() -> BuildResult<()> {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let mut pair = coupling_line(&[a, b])?;
    drive_coupling(&mut pair, square(40, 0.4)?)
}

#[kernel]
fn controlled_pump() -> BuildResult<()> {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let mut pair = coupling_line(&[a, b])?;
    let tone = coupling_tone(
        &pair,
        CouplingPump {
            frequency_hz: 70e6,
            followers: [(0, 2), (1, -1)],
        },
    )?;
    shift_phase(tone, 0.31)?;
    drive_coupling_with_tone(&mut pair, square(40, 0.4)?, tone)
}

#[kernel]
fn arbitrary_pump() -> BuildResult<()> {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let mut pair = coupling_line(&[a, b])?;
    let tone = coupling_tone(&pair)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    shift_phase(tone, 0.31)?;
    drive_coupling_with_tone(&mut pair, square_complex(40, &amplitude, 0.21)?, tone)?;
    drive_coupling_with_tone(&mut pair, square_complex(40, -0.33, 0.42)?, tone)
}

#[test]
fn arbitrary_control_matches_python_batches_in_windows_and_sweeps()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture: ArbitraryControl = serde_json::from_str(include_str!(
        "../../../tests/parity/arbitrary_coupling_control.json"
    ))?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let trace = calls.clone();
    let system = QuantumSystem::from_dict(&fixture.definition)?.with_coupling_control_callback(
        [1, 0],
        move |samples| match samples {
            CouplingControlSamples::Baseband(samples) => {
                trace
                    .lock()
                    .unwrap()
                    .push(("baseband".to_owned(), samples.len(), samples[0], 0.0));
                Ok(samples
                    .iter()
                    .map(|x| Complex64::new(1e6 + 17e6 * x * x, 0.0))
                    .collect())
            }
            CouplingControlSamples::Pump(samples) => {
                trace.lock().unwrap().push((
                    "pump".to_owned(),
                    samples.len(),
                    samples[0].real,
                    samples[0].imaginary,
                ));
                Ok(samples
                    .iter()
                    .map(|z| {
                        let (x, y) = (z.real, z.imaginary);
                        Complex64::new(1e6 + 18e6 * x * x + 9e6 * y, 7e6 * x - 13e6 * x * y)
                    })
                    .collect())
            }
        },
    )?;
    assert_eq!(
        *calls.lock().unwrap(),
        [("baseband".to_owned(), 1, 0.0, 0.0)]
    );
    assert!(
        system
            .try_as_dict()
            .unwrap_err()
            .to_string()
            .contains("couplings[0].control")
    );
    let system = system.with_coupling_operator([0, 1], |input| {
        let dim = input.levels.iter().product();
        let [a, b] = input.lowering;
        Ok(rotating_matrix(a, b, dim))
    })?;
    let target = system.target()?;
    let options = CompileOptions::default();
    let baseband = compile(&controlled_baseband(&target)?, &options)?.lower(&[])?;
    let pump = compile(&arbitrary_pump(&target)?, &options)?;
    let initial: Vec<_> = fixture
        .initial
        .iter()
        .map(|&[re, im]| Complex64::new(re, im))
        .collect();
    let options = SimOptions {
        initial_state_vector: Some(&initial),
        program: CpuProgramOptions {
            window_ns: Some([0.0, fixture.window_ns]),
            ..CpuProgramOptions::default()
        },
        ..SimOptions::default()
    };
    calls.lock().unwrap().clear();
    let result = simulate(&baseband, &options)?;
    compare(
        result.density.density(),
        &fixture.cases["baseband"].density,
        2e-6,
    );
    assert_eq!(*calls.lock().unwrap(), fixture.cases["baseband"].calls);

    calls.lock().unwrap().clear();
    let sweep = simulate_sweep(
        &pump,
        &[3],
        [
            [Argument::Float(0.26)],
            [Argument::Float(0.41)],
            [Argument::Float(0.26)],
        ],
        &options,
    )?;
    let mut expected_calls = Vec::new();
    for (result, label) in sweep.members().iter().zip(["pump_a", "pump_b", "pump_a"]) {
        compare(
            result.density.density(),
            &fixture.cases[label].density,
            2e-6,
        );
        expected_calls.extend_from_slice(&fixture.cases[label].calls);
    }
    assert_eq!(*calls.lock().unwrap(), expected_calls);
    Ok(())
}

#[test]
fn pair_control_callback_preserves_errors_and_releases_its_context()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture: ArbitraryControl = serde_json::from_str(include_str!(
        "../../../tests/parity/arbitrary_coupling_control.json"
    ))?;
    let mode = Arc::new(AtomicUsize::new(0));
    let lifetime = Arc::downgrade(&mode);
    {
        let observed = mode.clone();
        let plain = QuantumSystem::from_dict(&fixture.definition)?;
        let system = plain.with_coupling_control_callback([0, 1], move |samples| {
            let CouplingControlSamples::Baseband(samples) = samples else {
                return Err(Error::NotFound("unexpected pump callback".into()));
            };
            match observed.load(Ordering::Relaxed) {
                1 => return Err(Error::NotFound("test callback calibration".into())),
                2 => panic!("test callback panic"),
                _ => {}
            }
            Ok(vec![Complex64::new(1e6, 0.0); samples.len()])
        })?;
        let target = system.target()?;
        let program =
            compile(&controlled_baseband(&target)?, &CompileOptions::default())?.lower(&[])?;
        drop(mode);
        let state = lifetime.upgrade().expect("the system owns the callback");
        state.store(1, Ordering::Relaxed);
        let error = simulate(&program, &SimOptions::default()).unwrap_err();
        assert!(matches!(error, Error::NotFound(ref name) if name == "test callback calibration"));
        state.store(2, Ordering::Relaxed);
        let error = simulate(&program, &SimOptions::default()).unwrap_err();
        assert!(
            matches!(error, Error::InvalidSimulationInput(ref reason) if reason.contains("panicked"))
        );
        state.store(0, Ordering::Relaxed);
        simulate(&program, &SimOptions::default())?;
    }
    assert!(lifetime.upgrade().is_none());
    Ok(())
}

#[kernel]
fn inferred_pump() -> BuildResult<()> {
    let a = qudit(0)?;
    let b = qudit(1)?;
    let mut pair = coupling_line(&[a, b])?;
    let tone = coupling_tone(&pair)?;
    let reused = coupling_tone(&pair)?;
    shift_phase(reused, 0.31)?;
    drive_coupling_with_tone(&mut pair, square(40, 0.4)?, tone)
}

#[test]
fn inferred_pump_keeps_compiled_frequency_on_a_windowed_alternate_system()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture: InferredPump = serde_json::from_str(include_str!(
        "../../../tests/parity/inferred_coupling_pump.json"
    ))?;
    let plain = QuantumSystem::from_dict(&fixture.definition)?;
    let exchange = plain.target()?.coupling_pump([1, 0])?;
    assert_eq!(exchange.frequency_hz, 3.93e9);
    assert_eq!(exchange.followers, [(0, -1), (1, 1)]);
    let compiled_shapes = Arc::new(Mutex::new(Vec::new()));
    let compile_observed = compiled_shapes.clone();
    let system = plain.with_coupling_operator([0, 1], move |input| {
        let [da, db] = input.levels;
        let dim = da * db;
        compile_observed.lock().unwrap().push([dim, dim]);
        let [a, b] = input.lowering;
        let mut matrix = rotating_matrix(a, b, dim);
        for (value, weak) in matrix.iter_mut().zip(a) {
            value.real += weak.real * 1e-16;
        }
        Ok(matrix)
    })?;
    let target = system.target()?;
    let tone = target.coupling_pump([1, 0])?;
    assert_eq!(tone.frequency_hz, fixture.frequency_hz);
    assert_eq!(tone.followers, fixture.followers);
    compiled_shapes.lock().unwrap().clear();
    let program = compile(&inferred_pump(&target)?, &CompileOptions::default())?.lower(&[])?;
    assert_eq!(*compiled_shapes.lock().unwrap(), fixture.compile_shape);

    let alternate_shapes = Arc::new(Mutex::new(Vec::new()));
    let alternate_observed = alternate_shapes.clone();
    let alternate = QuantumSystem::from_dict(&fixture.alternate)?.with_coupling_operator(
        [0, 1],
        move |input| {
            let [da, db] = input.levels;
            let dim = da * db;
            alternate_observed.lock().unwrap().push([dim, dim]);
            let [a, b] = input.lowering;
            Ok(product(&product(a, a, dim), &adjoint(b, dim), dim)
                .into_iter()
                .map(|z| Complex64::new(0.7 * z.real, 0.7 * z.imaginary))
                .collect())
        },
    )?;
    let initial: Vec<_> = fixture
        .initial
        .iter()
        .map(|&[re, im]| Complex64::new(re, im))
        .collect();
    let result = simulate(
        &program,
        &SimOptions {
            quantum_system: Some(&alternate),
            program: CpuProgramOptions {
                level_counts: &fixture.levels,
                window_ns: Some([0.0, fixture.end_ns]),
                ..CpuProgramOptions::default()
            },
            initial_state_vector: Some(&initial),
            ..SimOptions::default()
        },
    )?;
    assert_eq!(*compiled_shapes.lock().unwrap(), fixture.compile_shape);
    assert_eq!(*alternate_shapes.lock().unwrap(), fixture.alternate_shape);
    compare(result.density.density(), &fixture.density, 2e-6);

    let diagonal = plain.with_coupling_operator([0, 1], |input| {
        let dim = input.levels.iter().product();
        let [a, _] = input.lowering;
        Ok(product(&adjoint(a, dim), a, dim))
    })?;
    let failure = diagonal.target()?.coupling_pump([0, 1]).unwrap_err();
    assert!(failure.to_string().contains("has no tone"));

    let many = plain.with_coupling_operator([0, 1], |input| {
        let [a, b] = input.lowering;
        Ok(a.iter()
            .zip(b)
            .map(|(a, b)| Complex64::new(a.real + b.real, 0.0))
            .collect())
    })?;
    let failure = many.target()?.coupling_pump([0, 1]).unwrap_err();
    assert!(failure.to_string().contains("tone is at one frequency"));
    Ok(())
}

#[test]
fn controlled_coupling_cpu_matches_python() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: ControlledCases = serde_json::from_str(include_str!(
        "../../../tests/parity/controlled_coupling_operator.json"
    ))?;
    let plain = QuantumSystem::from_dict(&fixture.definition)?;
    let system = plain.with_coupling_operator([0, 1], |input| {
        let [a, b] = input.levels;
        let [first, second] = input.lowering;
        Ok(rotating_matrix(first, second, a * b))
    })?;
    let target = system.target()?;
    let initial: Vec<_> = fixture
        .initial
        .iter()
        .map(|&[re, im]| Complex64::new(re, im))
        .collect();
    let options = SimOptions {
        program: CpuProgramOptions {
            level_counts: &fixture.levels,
            ..CpuProgramOptions::default()
        },
        initial_state_vector: Some(&initial),
        ..SimOptions::default()
    };
    for (name, kernel) in [
        ("baseband", controlled_baseband(&target)?),
        ("pump", controlled_pump(&target)?),
    ] {
        let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
        let result = simulate(&program, &options)?;
        assert_eq!(result.qudits, [0, 1]);
        compare(result.density.density(), &fixture.cases[name], 2e-6);
    }

    let zero = plain.with_coupling_operator([0, 1], |input| {
        Ok(vec![Complex64::default(); input.lowering[0].len()])
    })?;
    let program = compile(
        &controlled_pump(&zero.target()?)?,
        &CompileOptions::default(),
    )?
    .lower(&[])?;
    let result = simulate(&program, &options)?;
    assert_eq!(result.density.density()[2 * 6 + 2].real, 1.0);
    Ok(())
}

#[test]
fn static_coupling_cpu_matches_python() -> Result<(), Box<dyn std::error::Error>> {
    let cases: Vec<Case> = serde_json::from_str(include_str!(
        "../../../tests/parity/static_coupling_operator.json"
    ))?;
    for case in cases {
        let plain = QuantumSystem::from_dict(&case.definition)?;
        let calls = Arc::new(AtomicUsize::new(0));
        let enabled = Arc::new(AtomicBool::new(true));
        let [a, b] = case.levels.map(|n| n as usize);
        let dim = a * b;
        let counter = Arc::clone(&calls);
        let operator_enabled = Arc::clone(&enabled);
        let expected_lowerings = case.lowerings;
        let expected_operator = case.operator;
        let rotating = case.name == "rotating";
        let system = plain.with_coupling_operator([1, 0], move |input| {
            counter.fetch_add(1, Ordering::Relaxed);
            assert_eq!(input.levels, [a, b]);
            for (matrix, reference) in input.lowering.iter().zip(&expected_lowerings) {
                compare(matrix, reference, 1e-14);
            }
            let [first, second] = input.lowering;
            let matrix = if rotating {
                rotating_matrix(first, second, dim)
            } else {
                let n_a = product(&adjoint(first, dim), first, dim);
                let n_b = product(&adjoint(second, dim), second, dim);
                product(&n_a, &n_b, dim)
            };
            compare(&matrix, &expected_operator, 1e-14);
            Ok(if operator_enabled.load(Ordering::Relaxed) {
                matrix
            } else {
                vec![Complex64::default(); dim * dim]
            })
        })?;
        assert_ne!(plain.carrier_frequency(0), Some(case.frequencies[0]));
        for (qudit, frequency) in [0, 1].into_iter().zip(case.frequencies) {
            assert_eq!(system.carrier_frequency(qudit), Some(frequency));
        }
        assert!(matches!(
            system.try_as_dict(),
            Err(SystemError::Definition(_))
        ));
        let target = system.target()?;
        let program = compile(&idle_pair(&target)?, &CompileOptions::default())?.lower(&[])?;
        let initial: Vec<_> = case
            .initial
            .iter()
            .map(|&[re, im]| Complex64::new(re, im))
            .collect();
        let options = SimOptions {
            program: CpuProgramOptions {
                level_counts: &case.levels,
                ..CpuProgramOptions::default()
            },
            initial_state_vector: Some(&initial),
            ..SimOptions::default()
        };
        let observed = simulate(&program, &options)?;
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        compare(observed.density.density(), &case.density, 2e-6);

        let partial = compile(&idle_first(&target)?, &CompileOptions::default())?.lower(&[])?;
        let error = simulate(&partial, &SimOptions::default()).unwrap_err();
        assert!(error.to_string().contains("simulated with both its qudits"));
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        let plain_target = plain.target()?;
        let from_plain =
            compile(&idle_pair(&plain_target)?, &CompileOptions::default())?.lower(&[])?;
        let alternate = simulate(
            &from_plain,
            &SimOptions {
                quantum_system: Some(&system),
                ..options
            },
        )?;
        compare(alternate.density.density(), &case.density, 2e-6);
        assert_eq!(calls.load(Ordering::Relaxed), 2);

        enabled.store(false, Ordering::Relaxed);
        let reloaded = simulate(&program, &options)?;
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        for (row, left) in initial.iter().enumerate() {
            for (column, right) in initial.iter().enumerate() {
                let value = reloaded.density.density()[row * dim + column];
                assert!((value.real - left.real * right.real).abs() < 1e-10);
                assert!(value.imaginary.abs() < 1e-10);
            }
        }
    }
    Ok(())
}

fn rotating_matrix(first: &[Complex64], second: &[Complex64], dim: usize) -> Vec<Complex64> {
    let square = product(first, first, dim);
    let adjoint = adjoint(second, dim);
    product(&square, &adjoint, dim)
        .into_iter()
        .map(|entry| {
            Complex64::new(
                0.4 * entry.real - 0.7 * entry.imaginary,
                0.7 * entry.real + 0.4 * entry.imaginary,
            )
        })
        .collect()
}

fn compare(actual: &[Complex64], expected: &[[f64; 2]], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, &[re, im])) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual.real - re).hypot(actual.imaginary - im) <= tolerance,
            "entry {index}: expected ({re}, {im}), got {actual:?}",
        );
    }
}

fn adjoint(matrix: &[Complex64], dim: usize) -> Vec<Complex64> {
    (0..dim * dim)
        .map(|index| {
            let value = matrix[(index % dim) * dim + index / dim];
            Complex64::new(value.real, -value.imaginary)
        })
        .collect()
}

fn product(left: &[Complex64], right: &[Complex64], dim: usize) -> Vec<Complex64> {
    (0..dim * dim)
        .map(|index| {
            let row = index / dim;
            let col = index % dim;
            let mut result = Complex64::default();
            for mid in 0..dim {
                let a = left[row * dim + mid];
                let b = right[mid * dim + col];
                result.real += a.real * b.real - a.imaginary * b.imaginary;
                result.imaginary += a.real * b.imaginary + a.imaginary * b.real;
            }
            result
        })
        .collect()
}
