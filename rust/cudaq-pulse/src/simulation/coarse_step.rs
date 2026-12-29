// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use super::{CpuProgramOptions, coupling_operator::OperatorRotation};
use crate::{formatting::PythonGeneral, system::ResidualZZ};

const STEPS_PER_PERIOD: u32 = 20;
const MAX_HZ_NS: f64 = 1e9 / STEPS_PER_PERIOD as f64 * (1.0 + 1e-9);

/// An explicit simulation step is too coarse for the interactions it must resolve.
#[doc = include_str!("../python_links/simulation/CoarseStepWarning.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct CoarseStepWarning(String);

impl fmt::Display for CoarseStepWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl CoarseStepWarning {
    pub(super) fn oscillator(
        dt_ns: f64,
        clock_ghz: f64,
        options: &CpuProgramOptions<'_>,
        compiled_frequencies: &[f64],
        rotation: Option<OperatorRotation>,
    ) -> Option<Self> {
        let fastest = oscillator_frequency(options, compiled_frequencies, rotation);
        let (hz, source) = fastest.filter(|(hz, _)| hz * dt_ns > MAX_HZ_NS)?;
        let cause = source.description(hz);
        let step = PythonGeneral(dt_ns);
        let per_period = PythonGeneral(1e9 / (hz * dt_ns));
        let suggestion = step_suggestion(clock_ghz, hz);
        Some(Self(format!(
            "simulate(dt_ns={step}): {cause}, so a step of {step} ns takes {per_period:.3} steps \
             per period of it. A fixed-step integrator damps and dephases what it resolves with \
             fewer than {STEPS_PER_PERIOD} steps per period, so the result may be wrong. {suggestion}"
        )))
    }

    pub(super) fn neutral_atom(
        dt_ns: f64,
        clock_ghz: f64,
        modes: &[i64],
        terms: &[ResidualZZ],
    ) -> Option<Self> {
        let mut total_hz = 0.0;
        let mut strongest: Option<&ResidualZZ> = None;
        for term in neutral_pairs(modes, terms) {
            let rate = term.rate_hz.abs();
            total_hz += rate;
            if strongest.is_none_or(|current| rate > current.rate_hz.abs()) {
                strongest = Some(term);
            }
        }
        if !total_hz.is_finite() || total_hz * dt_ns <= MAX_HZ_NS {
            return None;
        }
        let strongest = strongest?;
        let [first, second] = strongest.qudits;
        let step = PythonGeneral(dt_ns);
        let total_mhz = PythonGeneral(total_hz / 1e6);
        let strongest_mhz = PythonGeneral(strongest.rate_hz.abs() / 1e6);
        let steps_per_period = PythonGeneral(1e9 / (total_hz * dt_ns));
        let cycle_ns = clock_ghz.recip();
        let bound = 1e9 / STEPS_PER_PERIOD as f64 / total_hz;
        let suggestion = suggested_step(cycle_ns, bound).map_or_else(
            || "Leave dt_ns out.".to_owned(),
            |(dt_ns, steps)| {
                format!(
                    "Pass dt_ns={dt_ns} or less ({steps} steps per {} ns clock cycle keep pulse \
                     edges on the step grid), or leave dt_ns out.",
                    PythonGeneral(cycle_ns)
                )
            },
        );
        Some(Self(format!(
            "simulate(dt_ns={step}): the pair terms (C6 / r^6) of the simulated atoms add to \
             {total_mhz:.4} MHz, the frequency of every atom in its Rydberg level; the strongest, \
             atoms {first} and {second}, is {strongest_mhz:.4} MHz. So a step of {step} ns takes \
             {steps_per_period:.3} steps per period of their sum. A fixed-step integrator damps \
             and dephases what it resolves with fewer than {STEPS_PER_PERIOD} steps per period, \
             so the result may be wrong. {suggestion}"
        )))
    }
}

pub(super) fn divergence_message(
    requested_step: Option<f64>,
    interval_step: Option<f64>,
    clock_ghz: f64,
    options: &CpuProgramOptions<'_>,
    compiled_frequencies: &[f64],
    rotation: Option<OperatorRotation>,
) -> String {
    let call = requested_step.map_or_else(
        || "simulate()".to_owned(),
        |step| format!("simulate(dt_ns={})", PythonGeneral(step)),
    );
    let Some(step) = interval_step else {
        return format!(
            "{call}: the integrator diverged: its state grew without bound, so there is no \
             result. Pass a smaller dt_ns."
        );
    };
    let step_text = PythonGeneral(step);
    let reason = if let Some((hz, source)) =
        oscillator_frequency(options, compiled_frequencies, rotation)
            .filter(|(hz, _)| hz * step > MAX_HZ_NS)
    {
        let mut cause = source.description(hz);
        cause[..1].make_ascii_uppercase();
        let per_period = PythonGeneral(1e9 / (hz * step));
        let suggestion = step_suggestion(clock_ghz, hz);
        format!(
            "{cause}, and a step of {step_text:.3} ns takes {per_period:.3} steps per period \
             of it: a fixed-step integrator needs {STEPS_PER_PERIOD} to be accurate and diverges \
             with fewer than about 2. {suggestion}"
        )
    } else {
        format!(
            "The step resolves every frequency of the qudits' levels and couplings, so a drive \
             or decay rate is too fast for it: pass a smaller dt_ns, such as dt_ns={:.3}.",
            PythonGeneral(step / 10.0)
        )
    };
    format!(
        "{call}: the integrator diverged: with a step of {step_text:.3} ns its state grew \
         without bound, so there is no result. {reason}"
    )
}

pub(super) fn default_timestep(
    clock_ghz: f64,
    options: &CpuProgramOptions<'_>,
    compiled_frequencies: &[f64],
    neutral_atom: bool,
    rotation: Option<OperatorRotation>,
) -> f64 {
    let cycle_ns = clock_ghz.recip();
    let fastest = frequency_bound(options, compiled_frequencies, neutral_atom, rotation);
    let timestep = 0.05_f64.min(1e9 / STEPS_PER_PERIOD as f64 / fastest);
    cycle_ns / (cycle_ns / timestep - 1e-9).ceil().max(1.0)
}

pub(super) fn coarsest_timestep(
    clock_ghz: f64,
    options: &CpuProgramOptions<'_>,
    compiled_frequencies: &[f64],
    schedule_step: f64,
    rotation: Option<OperatorRotation>,
) -> f64 {
    let cycle_ns = clock_ghz.recip();
    let oscillator =
        oscillator_frequency(options, compiled_frequencies, rotation).map_or(0.0, |(hz, _)| hz);
    let static_zz = options
        .residual_zz
        .iter()
        .map(|term| term.rate_hz.abs())
        .sum::<f64>();
    let fastest = oscillator.max(static_zz);
    let timestep = cycle_ns.min(1e9 / STEPS_PER_PERIOD as f64 / fastest);
    let bound = cycle_ns / (cycle_ns / timestep - 1e-9).ceil().max(1.0);
    if schedule_step < 0.05_f64.min(bound) * (1.0 - 1e-6) {
        return schedule_step;
    }
    schedule_step.max(bound)
}

fn frequency_bound(
    options: &CpuProgramOptions<'_>,
    compiled_frequencies: &[f64],
    neutral_atom: bool,
    rotation: Option<OperatorRotation>,
) -> f64 {
    let mut fastest =
        oscillator_frequency(options, compiled_frequencies, rotation).map_or(0.0, |(hz, _)| hz);
    if neutral_atom {
        let sum = neutral_pairs(options.modes, options.residual_zz)
            .map(|term| term.rate_hz.abs())
            .sum::<f64>();
        fastest = fastest.max(sum);
    }
    fastest
}

fn neutral_pairs<'a>(
    modes: &'a [i64],
    terms: &'a [ResidualZZ],
) -> impl Iterator<Item = &'a ResidualZZ> {
    terms.iter().filter(|term| {
        term.levels == Some([1, 1]) && term.qudits.iter().all(|id| modes.contains(id))
    })
}

fn oscillator_frequency(
    options: &CpuProgramOptions<'_>,
    compiled_frequencies: &[f64],
    rotation: Option<OperatorRotation>,
) -> Option<(f64, Source)> {
    let mut fastest = None;
    for &carrier in options.modes {
        let index = carrier as usize;
        let count = options.level_counts.get(index).copied().unwrap_or(2);
        if count < 3 {
            continue;
        }
        let alpha = options.anharmonicity_hz.get(index).copied().unwrap_or(0.0);
        let high = (count - 1) as f64;
        let spread = alpha.abs() * high * (high - 1.0) / 2.0;
        keep_fastest(&mut fastest, spread, Source::Ladder(carrier, count));
    }
    let frequencies = if options.qudit_frequency_hz.is_empty() {
        compiled_frequencies
    } else {
        options.qudit_frequency_hz
    };
    for coupling in options.couplings {
        let [left, right] = coupling.qudits;
        if !options.modes.contains(&left) || !options.modes.contains(&right) {
            continue;
        }
        if let (Some(a), Some(b)) = (
            frequencies.get(left as usize),
            frequencies.get(right as usize),
        ) {
            keep_fastest(&mut fastest, (a - b).abs(), Source::Exchange(left, right));
        }
    }
    if let Some(rotation) = rotation {
        keep_fastest(
            &mut fastest,
            rotation.hertz,
            Source::Operator(rotation.qudits),
        );
    }
    fastest
}

enum Source {
    Ladder(i64, i64),
    Exchange(i64, i64),
    Operator([i64; 2]),
}

impl Source {
    fn description(self, hz: f64) -> String {
        let frequency = if hz >= 1e9 {
            format!("{:.4} GHz", PythonGeneral(hz / 1e9))
        } else {
            format!("{:.4} MHz", PythonGeneral(hz / 1e6))
        };
        match self {
            Self::Ladder(carrier, count) => format!(
                "qudit {carrier} has {count} levels, and in its frame the coherence of levels \
                 0 and {} turns at {frequency}",
                count - 1
            ),
            Self::Exchange(a, b) => format!(
                "the exchange coupling of qudits {a} and {b} turns at their detuning, {frequency}"
            ),
            Self::Operator([a, b]) => {
                format!("the operator of the coupling of qudits {a} and {b} turns at {frequency}")
            }
        }
    }
}

fn keep_fastest(fastest: &mut Option<(f64, Source)>, hz: f64, source: Source) {
    if hz.is_finite() && fastest.as_ref().is_none_or(|(current, _)| hz > *current) {
        *fastest = Some((hz, source));
    }
}

fn step_suggestion(clock_ghz: f64, hz: f64) -> String {
    let cycle = clock_ghz.recip();
    let bound = 1e9 / STEPS_PER_PERIOD as f64 / hz;
    suggested_step(cycle, bound).map_or_else(
        || "Leave dt_ns out.".to_owned(),
        |(dt, steps)| format!(
            "Pass dt_ns={dt} or less ({steps} steps per {} ns clock cycle keep pulse edges on the step grid).",
            PythonGeneral(cycle)
        ),
    )
}

fn suggested_step(cycle_ns: f64, bound: f64) -> Option<(String, u64)> {
    let allowed = bound * (1.0 + 1e-9);
    let mut low = ((cycle_ns / bound - 1e-9).ceil() as u64).max(1);
    let printed = |count| format!("{:.3}", PythonGeneral(cycle_ns / count as f64));
    let fits = |step: &str| step.parse::<f64>().is_ok_and(|step| step <= allowed);
    let first = printed(low);
    if fits(&first) {
        return Some((first, low));
    }
    // The printed value can round above the bound. Find the first grid
    // division whose three-significant-digit spelling also fits.
    let mut high = low.checked_mul(2)?;
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if fits(&printed(middle)) {
            high = middle;
        } else {
            low = middle;
        }
    }
    Some((printed(high), high))
}
