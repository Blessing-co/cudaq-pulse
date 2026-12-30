// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{f64::consts::TAU, fmt::Write};

use super::{Complex64, ensemble::invalid};
use crate::{
    Error, Scheduled,
    system::{CustomCouplingOperator, PairControlCallback},
    target::SimulationFrequencyReference,
};

const RAD_PER_NS_PER_HZ: f64 = TAU * 1e-9;

#[derive(Clone, Copy)]
pub(super) struct OperatorRotation {
    pub(super) hertz: f64,
    pub(super) qudits: [i64; 2],
}

#[derive(Clone, Copy, Default)]
pub(super) struct OperatorTiming {
    pub(super) rotation: Option<OperatorRotation>,
    pub(super) native_steps: bool,
}

pub(super) fn prepare(
    program: &Scheduled,
    operators: &[CustomCouplingOperator],
    modes: &[i64],
    levels: &[i64],
    frequencies: &[f64],
    reference: SimulationFrequencyReference,
    callbacks: &[PairControlCallback],
) -> Result<(Option<Scheduled>, OperatorTiming), Error> {
    let mut terms = Terms::default();
    let mut controls = Vec::new();
    for operator in operators {
        let [a, b] = operator.qudits;
        let first = modes.contains(&a);
        let second = modes.contains(&b);
        if !first && !second || first != second && operator.strength_hz == Some(0.0) {
            continue;
        }
        let path = operator.index;
        if first != second {
            let missing = if first { b } else { a };
            return Err(invalid(format!(
                "couplings[{path}] (qudits {a} and {b}) states its own operator, which is simulated with both its qudits, and the program has no line on qudit {missing}"
            )));
        }
        let strength = operator.strength_hz.ok_or_else(|| {
            invalid(format!(
                "simulating needs the strength of couplings[{path}] (qudits {a} and {b})"
            ))
        })?;
        let dimensions = [a, b].map(|id| levels[id as usize] as usize);
        let matrix = operator.matrix(dimensions)?;
        let frequency = |carrier| {
            frequencies.get(carrier as usize).copied().ok_or_else(|| {
                invalid(format!(
                    "the operator of qudits {a} and {b} needs a frequency for qudit {carrier}"
                ))
            })
        };
        if let Some(control) = &operator.control {
            let table = control.table();
            controls.extend([a as f64, b as f64, table.amplitudes().len() as f64]);
            controls.extend(table.amplitudes());
            controls.extend(table.values());
        }
        let controlled = operator.control.is_some()
            || callbacks
                .iter()
                .any(|callback| callback.carriers == [a, b] || callback.carriers == [b, a]);
        terms.append_pair(PairOperator {
            qudits: operator.qudits,
            levels: dimensions,
            frequencies: [frequency(a)?, frequency(b)?],
            strength,
            matrix: &matrix,
            reference,
            controlled,
        })?;
    }
    if terms.values.is_empty() {
        return Ok((None, OperatorTiming::default()));
    }
    let mut attribute = String::from("{pulse.operator_terms = ");
    append_array(&mut attribute, &terms.values);
    if !controls.is_empty() {
        attribute.push_str(", qop.coupling_control_tables = ");
        append_array(&mut attribute, &controls);
    }
    attribute.push('}');
    Ok((
        Some(program.with_simulation_physics(&attribute)?),
        OperatorTiming {
            rotation: terms.rotation,
            native_steps: !controls.is_empty(),
        },
    ))
}

fn append_array(attribute: &mut String, values: &[f64]) {
    attribute.push_str("array<f64: ");
    for (index, value) in values.iter().enumerate() {
        if index != 0 {
            attribute.push_str(", ");
        }
        if *value == 0.0 {
            attribute.push_str("0.0");
        } else {
            write!(attribute, "{value:.17e}").expect("writing into a string");
        }
    }
    attribute.push('>');
}

struct PairOperator<'a> {
    qudits: [i64; 2],
    levels: [usize; 2],
    frequencies: [f64; 2],
    strength: f64,
    matrix: &'a [Complex64],
    reference: SimulationFrequencyReference,
    controlled: bool,
}

#[derive(Default)]
struct Terms {
    values: Vec<f64>,
    rotation: Option<OperatorRotation>,
}

struct OperatorFactor<'a> {
    qudits: [i64; 2],
    levels: [usize; 2],
    position: [usize; 2],
    entries: &'a [(usize, usize, Complex64)],
    rate: f64,
    amplitude: f64,
}

impl Terms {
    fn append_pair(&mut self, pair: PairOperator<'_>) -> Result<(), Error> {
        let start = self.values.len();
        let [mut da, mut db] = pair.levels;
        let dim = da * db;
        let swap = da > db;
        let mut qudits = pair.qudits;
        let [mut fa, mut fb] = pair.frequencies;
        if swap {
            std::mem::swap(&mut da, &mut db);
            std::mem::swap(&mut fa, &mut fb);
            qudits.reverse();
        }
        let at = |a, b| if swap { b * da + a } else { a * db + b };
        let max_shift = db as isize - 1;
        let mut entries = Vec::with_capacity(db);
        // Fixed changes of level turn at one frequency. Factor each group
        // exactly with matrix units for the smaller carrier and a matrix
        // along one diagonal of the larger carrier.
        for row_a in 0..da {
            for col_a in 0..da {
                let p = row_a as isize - col_a as isize;
                for q in -max_shift..=max_shift {
                    entries.clear();
                    for col_b in 0..db {
                        let Some(row_b) = col_b.checked_add_signed(q).filter(|&row| row < db)
                        else {
                            continue;
                        };
                        let value = pair.matrix[at(row_a, row_b) * dim + at(col_a, col_b)];
                        if value != Complex64::default() {
                            entries.push((row_b, col_b, value));
                        }
                    }
                    if entries.is_empty() {
                        continue;
                    }
                    if pair.reference == SimulationFrequencyReference::SharedReference && p + q != 0
                    {
                        let (p, q) = if swap { (q, p) } else { (p, q) };
                        return Err(invalid(format!(
                            "the custom coupling of qudits {:?} changes their levels by ({p}, {q}), which requires the shared reference frequency",
                            pair.qudits
                        )));
                    }
                    let hertz = p as f64 * fa + q as f64 * fb;
                    if !hertz.is_finite() {
                        return Err(invalid(
                            "a custom coupling operator must turn at a finite frequency",
                        ));
                    }
                    if pair.strength == 0.0 && !pair.controlled {
                        continue;
                    }
                    if pair.strength != 0.0
                        && hertz != 0.0
                        && self.rotation.is_none_or(|r| r.hertz < hertz.abs())
                    {
                        self.rotation = Some(OperatorRotation {
                            hertz: hertz.abs(),
                            qudits: pair.qudits,
                        });
                    }
                    let rate = RAD_PER_NS_PER_HZ * hertz;
                    let factor = OperatorFactor {
                        qudits,
                        levels: [da, db],
                        position: [row_a, col_a],
                        entries: &entries,
                        rate,
                        amplitude: RAD_PER_NS_PER_HZ * pair.strength,
                    };
                    self.append_factor(&factor, false, false);
                    self.append_factor(&factor, true, false);
                    if rate != 0.0 {
                        self.append_factor(&factor, false, true);
                        self.append_factor(&factor, true, true);
                    }
                }
            }
        }
        if pair.controlled && self.values.len() == start {
            // A zero operator still replaces the model's exchange on this line.
            self.append_factor(
                &OperatorFactor {
                    qudits,
                    levels: [da, db],
                    position: [0, 0],
                    entries: &[],
                    rate: 0.0,
                    amplitude: 0.0,
                },
                false,
                false,
            );
        }
        Ok(())
    }

    fn append_factor(&mut self, factor: &OperatorFactor<'_>, adjoint: bool, imaginary: bool) {
        let [a, b] = factor.qudits;
        let [da, db] = factor.levels;
        let rotating = factor.rate != 0.0;
        let amplitude = if rotating {
            2.0 * factor.amplitude
        } else {
            factor.amplitude
        };
        self.values.extend([
            a as f64,
            b as f64,
            f64::from(u8::from(rotating)),
            f64::from(u8::from(imaginary)),
            factor.rate,
            amplitude,
            da as f64,
            db as f64,
        ]);
        let base = self.values.len();
        let start_b = base + 2 * da * da;
        self.values.resize(start_b + 2 * db * db, 0.0);
        let orient = |row, col| if adjoint { (col, row) } else { (row, col) };
        let [row, col] = factor.position;
        let (row, col) = orient(row, col);
        let unit = base + 2 * (col * da + row);
        self.values[unit + usize::from(imaginary)] = if adjoint && imaginary { -1.0 } else { 1.0 };
        for &(row, col, value) in factor.entries {
            let (row, col) = orient(row, col);
            let index = start_b + 2 * (col * db + row);
            self.values[index] = value.real;
            self.values[index + 1] = if adjoint {
                -value.imaginary
            } else {
                value.imaginary
            };
        }
    }
}
