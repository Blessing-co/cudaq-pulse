// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use cudaq_pulse_sys as sys;

use super::{
    Branch, Complex64, CpuProgramOptions, DensityResult, ExpectationStatistics, ExpectationWeight,
    Operator, ReadoutMode, Sampler, SimOptions, SimulationBackend, SimulationResult, invalid,
};
use crate::{Error, Scheduled};

mod initial;
mod observable;
mod spectrum;

use initial::Initial;
use observable::Observable;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Summary {
    pub(super) count: usize,
    pub(super) populations: Option<Vec<Vec<f64>>>,
    pub(super) expectations: BTreeMap<i64, (ExpectationStatistics, f64)>,
}

struct Trajectory {
    ket: Vec<Complex64>,
    threshold: f64,
    random: u64,
}

struct Observation<'a> {
    number: i64,
    time: f64,
    operator: Observable<'a>,
    real: Vec<f64>,
    imaginary: Option<Vec<f64>>,
}

impl<'a> Observation<'a> {
    fn new(operator: Operator<'a>, dims: &[usize], count: usize) -> Result<Self, Error> {
        let observable = Observable::new(dims, &operator)?;
        Ok(Self {
            number: operator.number,
            time: operator.time,
            real: sample_storage(count)?,
            imaginary: observable
                .imaginary
                .map(|_| sample_storage(count))
                .transpose()?,
            operator: observable,
        })
    }

    fn sample(&mut self, trajectories: &[Trajectory]) {
        for trajectory in trajectories {
            let sample = self.operator.sample(&trajectory.ket);
            self.real.push(sample.real);
            if let Some(imaginary) = &mut self.imaginary {
                imaginary.push(sample.imaginary);
            }
        }
    }

    fn statistics(self, unresolved: f64) -> (i64, (ExpectationStatistics, f64)) {
        let (value, error) = estimate(&self.real, self.operator.real, unresolved);
        let (imaginary, imaginary_error) = self
            .imaginary
            .zip(self.operator.imaginary)
            .map_or((0.0, 0.0), |(samples, bounds)| {
                estimate(&samples, bounds, unresolved)
            });
        let statistics = ExpectationStatistics {
            value: Complex64::new(value, imaginary),
            error,
            weight: ExpectationWeight::Trajectories(self.real.len()),
        };
        (self.number, (statistics, imaginary_error))
    }
}

fn sample_storage(count: usize) -> Result<Vec<f64>, Error> {
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(count)
        .map_err(|_| invalid("trajectory expectation samples exceed the available storage"))?;
    Ok(samples)
}

// Keep at most 2 MiB of ket amplitudes live across expectation intervals,
// or one ket when a register is larger than that on its own.
const BATCH_AMPLITUDES: usize = 1 << 17;

pub(super) fn simulate(
    program: &Scheduled,
    options: &SimOptions<'_>,
    dims: Vec<usize>,
    operators: Vec<Operator<'_>>,
    times: [f64; 2],
) -> Result<SimulationResult, Error> {
    let module = program.simulation_module();
    if !matches!(options.backend, SimulationBackend::Cpu) {
        return Err(invalid(
            "this register is simulated by trajectories on the CPU backend",
        ));
    }
    if !options.handlers.is_empty()
        || !options.handlers_with_history.is_empty()
        || !program.random_indices().is_empty()
        || module.next_classical_call_with_iq(&[])?.is_some()
    {
        return Err(invalid("CPU trajectories do not take classical calls"));
    }
    if options.readout != ReadoutMode::Ideal
        || !options.readout_assignments.is_empty()
        || options.iq
    {
        return Err(invalid("CPU trajectories require ideal readout without IQ"));
    }
    if module
        .next_measurement(&[])?
        .is_some_and(|stop| stop.measurement.end_ns <= times[1])
    {
        return Err(invalid("CPU trajectories do not take measurements"));
    }
    let count = options.shots_count.ok_or_else(|| {
        invalid("this register is simulated by trajectories, one per shot; pass shots_count")
    })?;
    let dimension = dims.iter().product::<usize>();
    let initial = Initial::prepare(options, &dims, dimension)?;
    let unresolved = unresolved_jumps(program, options, &initial, times, count)?;
    let seed = options.seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |time| time.as_nanos() as u64)
    });
    let mut root = Sampler(seed);
    let mut observations = operators
        .into_iter()
        .map(|operator| Observation::new(operator, &dims, count))
        .collect::<Result<Vec<_>, _>>()?;
    let mut state = StateAccumulator::new(dimension, count)?;
    let batch_size = (BATCH_AMPLITUDES / dimension).max(1).min(count);
    let mut trajectories = Vec::with_capacity(batch_size);
    for start in (0..count).step_by(batch_size) {
        trajectories.clear();
        for _ in 0..batch_size.min(count - start) {
            let threshold = root.unit().max(f64::EPSILON / 4.0);
            let ket = initial.draw(&mut root)?;
            trajectories.push(Trajectory {
                ket,
                threshold,
                random: root.word(),
            });
        }
        let mut time = times[0];
        for observation in &mut observations {
            let stop = time.max(observation.time);
            evolve(program, options, &mut trajectories, [time, stop])?;
            time = stop;
            observation.sample(&trajectories);
        }
        evolve(program, options, &mut trajectories, [time, times[1]])?;
        for trajectory in &trajectories {
            state.accumulate(trajectory);
        }
    }
    let expectations = observations
        .into_iter()
        .map(|observation| observation.statistics(unresolved))
        .collect::<BTreeMap<_, _>>();
    let (density, populations) = state.finish(&dims);
    let branch = Branch {
        levels: Vec::new(),
        probability: 1.0,
        calls: Vec::new(),
        values: expectations
            .iter()
            .map(|(&key, (result, _))| (key, result.value))
            .collect(),
        true_levels: Vec::new(),
        state: Arc::new(density.clone()),
    };
    Ok(SimulationResult {
        density,
        dims,
        qudits: options.program.modes.to_vec(),
        measurements: Vec::new(),
        branches: vec![branch],
        records: Some(vec![Vec::new(); count]),
        times_ns: times,
        acceptance: 1.0,
        expectation_shots: None,
        trajectory: Some(Summary {
            count,
            populations,
            expectations,
        }),
        true_records: None,
        callback_iq: None,
        iq: None,
        coarse_step_warning: None,
        dressed_layout_warning: None,
    })
}

// Match the Python trajectory result's limit for an explicitly formed
// register density. Above it the mode populations are still available.
const DENSITY_LIMIT: usize = 2048;

struct StateAccumulator {
    density: DensityResult,
    basis_weights: Vec<f64>,
    count: f64,
}

impl StateAccumulator {
    fn new(dimension: usize, count: usize) -> Result<Self, Error> {
        let mut density = DensityResult {
            dimension,
            density: Vec::new(),
        };
        let mut basis_weights = Vec::new();
        if dimension <= DENSITY_LIMIT {
            let cells = dimension * dimension;
            density
                .density
                .try_reserve_exact(cells)
                .map_err(|_| invalid("trajectory density exceeds the available storage"))?;
            density.density.resize(cells, Complex64::default());
        } else {
            basis_weights
                .try_reserve_exact(dimension)
                .map_err(|_| invalid("trajectory populations exceed the available storage"))?;
            basis_weights.resize(dimension, 0.0);
        }
        Ok(Self {
            density,
            basis_weights,
            count: count as f64,
        })
    }

    fn accumulate(&mut self, trajectory: &Trajectory) {
        let scale = (norm(&trajectory.ket) * self.count).recip();
        if self.basis_weights.is_empty() {
            let dimension = self.density.dimension;
            for (row, left) in trajectory.ket.iter().enumerate() {
                for (column, right) in trajectory.ket.iter().enumerate() {
                    let entry = &mut self.density.density[row * dimension + column];
                    entry.real +=
                        scale * (left.real * right.real + left.imaginary * right.imaginary);
                    entry.imaginary +=
                        scale * (left.imaginary * right.real - left.real * right.imaginary);
                }
            }
        } else {
            for (weight, &amplitude) in self.basis_weights.iter_mut().zip(&trajectory.ket) {
                *weight += squared(amplitude) * scale;
            }
        }
    }

    fn finish(self, dims: &[usize]) -> (DensityResult, Option<Vec<Vec<f64>>>) {
        if self.basis_weights.is_empty() {
            return (self.density, None);
        }
        let mut stride = 1;
        let populations = dims
            .iter()
            .map(|&levels| {
                let mut values = vec![0.0; levels];
                for (basis, &weight) in self.basis_weights.iter().enumerate() {
                    values[basis / stride % levels] += weight;
                }
                stride *= levels;
                values
            })
            .collect();
        (self.density, Some(populations))
    }
}

fn evolve(
    program: &Scheduled,
    options: &SimOptions<'_>,
    trajectories: &mut [Trajectory],
    window: [f64; 2],
) -> Result<(), Error> {
    if window[0] == window[1] {
        return Ok(());
    }
    let settings = interval_options(options, window)?;
    let module = program.simulation_module();
    for trajectory in trajectories {
        module.evolve_cpu_trajectory(
            &settings,
            &mut trajectory.ket,
            &mut trajectory.threshold,
            &mut trajectory.random,
            program.pair_controls(),
        )?;
    }
    Ok(())
}

fn interval_options<'a>(
    options: &SimOptions<'a>,
    window: [f64; 2],
) -> Result<CpuProgramOptions<'a>, Error> {
    let steps = if let Some(step) = options.dt_ns {
        let count = ((window[1] - window[0]) / step - 1e-9).ceil();
        if count >= i64::MAX as f64 {
            return Err(invalid(
                "trajectory integration step count exceeds the supported range",
            ));
        }
        count.max(1.0) as usize
    } else {
        options.program.steps
    };
    Ok(CpuProgramOptions {
        window_ns: Some(window),
        steps,
        initial_density: &[],
        ..options.program
    })
}

// The Poisson mean for which fewer than 30 first jumps occur with a
// probability of 1 - erf(4 / sqrt(2)).
const RESOLVED_JUMPS: f64 = 55.67894548710412;

fn negligible(count: usize) -> f64 {
    1.0 / (60.0 * (count as f64).sqrt())
}

fn unresolved_jumps(
    program: &Scheduled,
    options: &SimOptions<'_>,
    initial: &Initial<'_>,
    times: [f64; 2],
    count: usize,
) -> Result<f64, Error> {
    if times[0] == times[1] {
        return Ok(0.0);
    }
    let module = program.simulation_module();
    let settings = interval_options(options, times)?;
    let mut probabilities: Option<Vec<sys::cqp_cpu_first_jump>> = None;
    let mut add_channels = |ket: &[Complex64], weight: f64| -> Result<(), Error> {
        let mut channels =
            module.cpu_trajectory_first_jumps(&settings, ket, program.pair_controls())?;
        for channel in &mut channels {
            if !(channel.probability >= 0.0 && channel.probability.is_finite()) {
                return Err(invalid("CPU trajectory first-jump probabilities diverged"));
            }
            channel.probability *= weight;
        }
        if let Some(total) = &mut probabilities {
            for (total, channel) in total.iter_mut().zip(channels) {
                total.probability += channel.probability;
            }
        } else {
            probabilities = Some(channels);
        }
        Ok(())
    };
    let mut left_out = 0.0;
    match initial {
        Initial::Ket(ket) => add_channels(ket, 1.0)?,
        Initial::Mixture(mixture) => {
            let bound = negligible(count);
            let mut ket = vec![Complex64::default(); mixture.weights.len()];
            for (basis, &weight) in mixture.weights.iter().enumerate() {
                if weight <= bound {
                    left_out += weight;
                } else {
                    mixture.state(basis, &mut ket);
                    add_channels(&ket, weight)?;
                }
            }
        }
    }
    check_jump_resolution(options, &probabilities.unwrap_or_default(), count)
        .map(|unresolved| unresolved + left_out)
}

fn check_jump_resolution(
    options: &SimOptions<'_>,
    channels: &[sys::cqp_cpu_first_jump],
    count: usize,
) -> Result<f64, Error> {
    let mut needed = count;
    let mut first = None;
    let mut limiting = None;
    loop {
        let open = channels
            .iter()
            .enumerate()
            .filter(|(_, channel)| {
                let p = channel.probability;
                p > negligible(needed) && p * (needed as f64) < RESOLVED_JUMPS
            })
            .min_by(|(_, a), (_, b)| a.probability.total_cmp(&b.probability));
        let Some((index, channel)) = open else { break };
        first.get_or_insert(index);
        limiting = Some(index);
        needed = ((RESOLVED_JUMPS / channel.probability).ceil() as usize).max(
            needed.checked_add(1).ok_or_else(|| {
                invalid("no supported trajectory count resolves every first-jump channel")
            })?,
        );
    }
    if let (Some(first), Some(limiting)) = (first, limiting) {
        let channel = channels[first];
        let first_name = jump_name(options, channel, first);
        let mut error = format!(
            "{count} trajectories cannot resolve a branch of probability {:.2e} ({first_name}); use at least {needed}",
            channel.probability
        );
        if limiting != first {
            let channel = channels[limiting];
            let name = jump_name(options, channel, limiting);
            error.push_str(&format!(
                ", which a branch of probability {:.2e} ({name}) sets",
                channel.probability
            ));
        }
        return Err(invalid(error));
    }
    Ok(channels
        .iter()
        .map(|channel| channel.probability)
        .filter(|&p| p * (count as f64) < RESOLVED_JUMPS)
        .sum())
}

fn jump_name(options: &SimOptions<'_>, channel: sys::cqp_cpu_first_jump, index: usize) -> String {
    let Some(&carrier) = usize::try_from(channel.mode)
        .ok()
        .and_then(|mode| options.program.modes.get(mode))
    else {
        return format!("jump channel {index}");
    };
    let kind = match channel.kind {
        sys::CQP_CPU_JUMP_DECAY => "decay",
        sys::CQP_CPU_JUMP_EXCITATION => "thermal excitation",
        sys::CQP_CPU_JUMP_DEPHASING => "dephasing",
        _ => "a jump",
    };
    if let Some(qudit) = options
        .quantum_system
        .and_then(|system| system.qudits().get(&carrier))
        && !qudit.label.is_empty()
    {
        format!("{kind} on qudit {carrier} ({:?})", qudit.label)
    } else {
        format!("{kind} on qudit {carrier}")
    }
}

fn squared(value: Complex64) -> f64 {
    value.real * value.real + value.imaginary * value.imaginary
}

fn norm(ket: &[Complex64]) -> f64 {
    ket.iter().copied().map(squared).sum()
}

// ln(2 / alpha) for the two-sided confidence of four normal standard errors.
const LOG_CAPITAL: f64 = 10.360101486527292;

fn estimate(samples: &[f64], (low, high): (f64, f64), unresolved: f64) -> (f64, f64) {
    let count = samples.len() as f64;
    let average = samples.iter().sum::<f64>() / count;
    let span = high - low;
    let unit: Vec<_> = samples
        .iter()
        .map(|value| {
            if span > 0.0 {
                ((value - low) / span).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    let complement: Vec<_> = unit.iter().map(|value| 1.0 - value).collect();
    let error = if samples.len() == 1 {
        f64::NAN
    } else if span == 0.0 {
        0.0
    } else {
        let mut sum = 0.5;
        let mut spread = 0.25;
        let bets = unit
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                let before = (index + 1) as f64;
                let bet = ((2.0 * LOG_CAPITAL / count) / (spread / before)).sqrt();
                sum += value;
                spread += (value - sum / (before + 1.0)).powi(2);
                bet
            })
            .collect::<Vec<_>>();
        let centre = unit.iter().sum::<f64>() / count;
        let lower = lowest_mean(&unit, &bets);
        let upper = 1.0 - lowest_mean(&complement, &bets);
        span * ((centre - lower).max(upper - centre).max(0.0) + unresolved)
    };
    (average, error)
}

fn lowest_mean(values: &[f64], bets: &[f64]) -> f64 {
    let excess = |candidate: f64| {
        let cap = 0.75 / candidate;
        values
            .iter()
            .zip(bets)
            .map(|(&value, &bet)| ((value - candidate) * bet.min(cap)).ln_1p())
            .sum::<f64>()
            - LOG_CAPITAL
    };
    if excess(0.0) < 0.0 {
        return 0.0;
    }
    let (mut lower, mut upper) = (0.0, 1.0);
    for _ in 0..52 {
        let point = (lower + upper) * 0.5;
        if excess(point) >= 0.0 {
            lower = point;
        } else {
            upper = point;
        }
    }
    lower
}
