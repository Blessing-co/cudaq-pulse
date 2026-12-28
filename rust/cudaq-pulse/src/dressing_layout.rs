// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Eigensystem, Matrix, SpectrumError, float_sum, jacobi, sector_basis};

type IndexedExchange = (usize, usize, f64);
const FREQUENCY_TOLERANCE_HZ: f64 = 1e-3;
const WARNING_TOLERANCE_HZ: f64 = 1.0;

/// Fit the frequencies of the retained register to its whole-system
/// single-excitation spectrum, while retaining its internal exchange. An
/// inexact fit reports the dominant modes and largest residual in hertz.
pub(crate) fn project_layout_frequencies(
    frequencies: &mut [f64],
    dressed: &[f64],
    exchange: &[IndexedExchange],
) -> Result<Option<(Vec<usize>, f64)>, SpectrumError> {
    if exchange.is_empty() {
        frequencies.copy_from_slice(dressed);
        return Ok(None);
    }
    let mut targets = dressed.to_vec();
    targets.sort_unstable_by(f64::total_cmp);
    let mut current = single_excitation_fit(frequencies, &targets, exchange)?;
    let mut damping = 1e-9;
    for _ in 0..200 {
        if current.worst < FREQUENCY_TOLERANCE_HZ || damping > 1e12 {
            break;
        }
        let n = frequencies.len();
        let mut normal = Matrix::zeros(n)?;
        let mut gradient = vec![0.0; n];
        for (i, entry) in gradient.iter_mut().enumerate() {
            for j in 0..n {
                normal[(i, j)] = float_sum(current.weights.iter().map(|row| row[i] * row[j]));
            }
            normal[(i, i)] += damping;
            *entry = float_sum(
                current
                    .weights
                    .iter()
                    .zip(&current.error)
                    .map(|(row, &error)| row[i] * error),
            );
        }
        let step = solve(normal, gradient);
        let trial: Vec<_> = frequencies
            .iter()
            .zip(step)
            .map(|(&frequency, delta)| frequency + delta)
            .collect();
        if trial.iter().all(|frequency| frequency.is_finite()) {
            let fit = single_excitation_fit(&trial, &targets, exchange)?;
            if fit.worst < current.worst {
                frequencies.copy_from_slice(&trial);
                current = fit;
                damping /= 10.0;
                continue;
            }
        }
        damping *= 10.0;
    }
    if current.worst <= WARNING_TOLERANCE_HZ {
        return Ok(None);
    }
    let modes = current
        .weights
        .iter()
        .zip(current.error)
        .filter(|(_, error)| error.abs() > WARNING_TOLERANCE_HZ)
        .filter_map(|(weights, _)| {
            weights
                .iter()
                .enumerate()
                .max_by(|(a, lhs), (b, rhs)| lhs.total_cmp(rhs).then_with(|| b.cmp(a)))
                .map(|(index, _)| index)
        })
        .collect();
    Ok(Some((modes, current.worst)))
}

struct LayoutFit {
    error: Vec<f64>,
    weights: Vec<Vec<f64>>,
    worst: f64,
}

fn single_excitation_fit(
    frequencies: &[f64],
    targets: &[f64],
    exchange: &[IndexedExchange],
) -> Result<LayoutFit, SpectrumError> {
    let n = frequencies.len();
    let centre = float_sum(frequencies.iter().copied()) / n as f64;
    let mut matrix = Matrix::zeros(n)?;
    for (i, &frequency) in frequencies.iter().enumerate() {
        matrix[(i, i)] = frequency - centre;
    }
    for &(a, b, strength) in exchange {
        matrix[(a, b)] += strength;
        matrix[(b, a)] += strength;
    }
    let eigen = jacobi(matrix)?;
    let order = eigen.sorted_columns();
    let error: Vec<_> = targets
        .iter()
        .zip(&order)
        .map(|(&target, &column)| target - (eigen.values[column] + centre))
        .collect();
    let worst = error.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let weights = order
        .into_iter()
        .map(|column| {
            (0..n)
                .map(|row| eigen.vectors[(row, column)].powi(2))
                .collect()
        })
        .collect();
    Ok(LayoutFit {
        error,
        weights,
        worst,
    })
}

/// Adjust the retained anharmonicities to keep the marked whole-system
/// second-level energies, with the already fitted single-excitation frames.
pub(crate) fn project_layout_anharmonicities(
    frequencies: &[f64],
    anharmonicities: &mut [f64],
    levels: &[usize],
    targets: &[(usize, f64)],
    exchange: &[IndexedExchange],
) -> Result<(), SpectrumError> {
    if targets.is_empty() {
        return Ok(());
    }
    if exchange.is_empty() {
        for &(mode, target) in targets {
            anharmonicities[mode] = target - 2.0 * frequencies[mode];
        }
        return Ok(());
    }
    let tops: Vec<_> = levels.iter().map(|&levels| (levels - 1).min(2)).collect();
    let basis = sector_basis(&tops, 2)?;
    let labelled_states: Vec<_> = targets
        .iter()
        .map(|&(mode, _)| {
            basis
                .iter()
                .position(|state| state[mode] == 2)
                .ok_or(SpectrumError::InvalidLadder)
        })
        .collect::<Result<_, _>>()?;
    for _ in 0..30 {
        let eigen = second_excitation(frequencies, anharmonicities, &tops, &basis, exchange)?;
        let n = targets.len();
        let mut miss = Vec::with_capacity(n);
        let mut weights = Matrix::zeros(n)?;
        for (row, ((_, target), &label)) in targets.iter().zip(&labelled_states).enumerate() {
            let column = labelled_column(&eigen, label);
            miss.push(target - eigen.values[column]);
            for (i, &(mode, _)) in targets.iter().enumerate() {
                weights[(row, i)] = float_sum(
                    basis
                        .iter()
                        .enumerate()
                        .filter(|(_, occupations)| occupations[mode] == 2)
                        .map(|(state, _)| eigen.vectors[(state, column)].powi(2)),
                );
            }
        }
        if miss
            .iter()
            .all(|error| error.abs() < FREQUENCY_TOLERANCE_HZ)
        {
            break;
        }
        for (&(mode, _), shift) in targets.iter().zip(solve(weights, miss)) {
            let alpha = anharmonicities[mode] + shift;
            if !alpha.is_finite() {
                return Err(SpectrumError::NonFinite);
            }
            anharmonicities[mode] = alpha;
        }
    }
    Ok(())
}

pub(crate) fn dressed_second_level(
    mode: usize,
    frequencies: &[f64],
    anharmonicities: &[f64],
    levels: &[usize],
    exchange: &[IndexedExchange],
) -> Result<f64, SpectrumError> {
    let mut tops: Vec<_> = levels.iter().map(|&levels| (levels - 1).min(2)).collect();
    tops[mode] = 2;
    let basis = sector_basis(&tops, 2)?;
    let bare = basis
        .iter()
        .position(|state| state[mode] == 2)
        .ok_or(SpectrumError::InvalidLadder)?;
    let eigen = second_excitation(frequencies, anharmonicities, &tops, &basis, exchange)?;
    Ok(eigen.values[labelled_column(&eigen, bare)])
}

fn second_excitation(
    frequencies: &[f64],
    anharmonicities: &[f64],
    tops: &[usize],
    basis: &[Vec<usize>],
    exchange: &[IndexedExchange],
) -> Result<Eigensystem, SpectrumError> {
    let mut matrix = Matrix::zeros(basis.len())?;
    let mut moved = vec![0; tops.len()];
    for (column, state) in basis.iter().enumerate() {
        matrix[(column, column)] = float_sum(state.iter().enumerate().map(|(mode, &level)| {
            if level == 2 {
                2.0 * frequencies[mode] + anharmonicities[mode]
            } else {
                level as f64 * frequencies[mode]
            }
        }));
        for &(a, b, strength) in exchange {
            for (raised, lowered) in [(a, b), (b, a)] {
                let (up, down) = (state[raised], state[lowered]);
                if down == 0 || up == tops[raised] {
                    continue;
                }
                moved.copy_from_slice(state);
                moved[raised] += 1;
                moved[lowered] -= 1;
                let row = basis
                    .binary_search(&moved)
                    .map_err(|_| SpectrumError::InvalidLadder)?;
                matrix[(row, column)] += strength * (((up + 1) * down) as f64).sqrt();
            }
        }
    }
    jacobi(matrix)
}

fn labelled_column(eigen: &Eigensystem, state: usize) -> usize {
    let mut ordered = eigen.sorted_columns().into_iter();
    let first = ordered
        .next()
        .expect("the excitation sector has a labelled state");
    ordered.fold(first, |best, column| {
        if eigen.vectors[(state, column)].abs() > eigen.vectors[(state, best)].abs() {
            column
        } else {
            best
        }
    })
}

fn solve(mut matrix: Matrix, mut rhs: Vec<f64>) -> Vec<f64> {
    let n = rhs.len();
    for column in 0..n {
        let mut pivot = column;
        for row in column + 1..n {
            if matrix[(row, column)].abs() > matrix[(pivot, column)].abs() {
                pivot = row;
            }
        }
        for entry in column..n {
            matrix.data.swap(column * n + entry, pivot * n + entry);
        }
        rhs.swap(column, pivot);
        let diagonal = matrix[(column, column)];
        if diagonal == 0.0 {
            continue;
        }
        let pivot_rhs = rhs[column];
        for (row, residual) in rhs.iter_mut().enumerate().skip(column + 1) {
            let ratio = matrix[(row, column)] / diagonal;
            for entry in column..n {
                let source = matrix[(column, entry)];
                matrix[(row, entry)] -= ratio * source;
            }
            *residual -= ratio * pivot_rhs;
        }
    }
    let mut solution = vec![0.0; n];
    for row in (0..n).rev() {
        let diagonal = matrix[(row, row)];
        if diagonal != 0.0 {
            let known =
                float_sum((row + 1..n).map(|column| matrix[(row, column)] * solution[column]));
            solution[row] = (rhs[row] - known) / diagonal;
        }
    }
    solution
}
