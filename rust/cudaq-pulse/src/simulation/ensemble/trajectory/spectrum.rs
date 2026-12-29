// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Complex64, Error, invalid};

pub(super) fn conj(value: Complex64) -> Complex64 {
    Complex64::new(value.real, -value.imaginary)
}

pub(super) fn scale(value: Complex64, factor: f64) -> Complex64 {
    Complex64::new(value.real * factor, value.imaginary * factor)
}

pub(super) fn multiply(left: Complex64, right: Complex64) -> Complex64 {
    Complex64::new(
        left.real * right.real - left.imaginary * right.imaginary,
        left.real * right.imaginary + left.imaginary * right.real,
    )
}

pub(super) fn add(left: Complex64, right: Complex64) -> Complex64 {
    Complex64::new(left.real + right.real, left.imaginary + right.imaginary)
}

fn rotate(
    left: Complex64,
    right: Complex64,
    cosine: f64,
    sine: Complex64,
) -> (Complex64, Complex64) {
    (
        add(
            scale(left, cosine),
            multiply(right, scale(conj(sine), -1.0)),
        ),
        add(multiply(left, sine), scale(right, cosine)),
    )
}

// Cyclic Jacobi rotations diagonalize a Hermitian matrix using its lower
// triangle. When requested, the same rotations accumulate the eigenvectors
// as columns in row-major order.
pub(super) fn diagonalize(
    mut matrix: Vec<Complex64>,
    n: usize,
    with_vectors: bool,
) -> Result<(Vec<f64>, Vec<Complex64>), Error> {
    let maximum = matrix.iter().fold(0.0_f64, |largest, entry| {
        largest.max(entry.real.abs()).max(entry.imaginary.abs())
    });
    let mut vectors = Vec::new();
    if with_vectors {
        vectors.resize(n * n, Complex64::default());
        for index in 0..n {
            vectors[index * (n + 1)].real = 1.0;
        }
    }
    if maximum == 0.0 {
        return Ok((vec![0.0; n], vectors));
    }
    for row in 0..n {
        matrix[row * (n + 1)] = Complex64::new(matrix[row * (n + 1)].real / maximum, 0.0);
        for column in 0..row {
            let entry = matrix[row * n + column];
            let entry = Complex64::new(entry.real / maximum, entry.imaginary / maximum);
            matrix[row * n + column] = entry;
            matrix[column * n + row] = conj(entry);
        }
    }
    let tolerance = f64::EPSILON * n as f64;
    for _ in 0..48 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let off = matrix[p * n + q];
                let magnitude = off.real.hypot(off.imaginary);
                if magnitude <= tolerance {
                    continue;
                }
                rotated = true;
                let delta = (matrix[q * (n + 1)].real - matrix[p * (n + 1)].real) * 0.5;
                let tangent = magnitude.copysign(delta) / (delta.abs() + delta.hypot(magnitude));
                let cosine = (1.0 + tangent * tangent).sqrt().recip();
                let sine = scale(off, cosine * tangent / magnitude);
                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let (left, right) = rotate(matrix[k * n + p], matrix[k * n + q], cosine, sine);
                    matrix[k * n + p] = left;
                    matrix[k * n + q] = right;
                    matrix[p * n + k] = conj(left);
                    matrix[q * n + k] = conj(right);
                }
                matrix[p * (n + 1)].real -= tangent * magnitude;
                matrix[q * (n + 1)].real += tangent * magnitude;
                matrix[p * n + q] = Complex64::default();
                matrix[q * n + p] = Complex64::default();
                for row in vectors.chunks_exact_mut(n) {
                    (row[p], row[q]) = rotate(row[p], row[q], cosine, sine);
                }
            }
        }
        if !rotated {
            let values = matrix
                .iter()
                .step_by(n + 1)
                .map(|entry| entry.real * maximum)
                .collect::<Vec<_>>();
            if values.iter().all(|value| value.is_finite()) {
                return Ok((values, vectors));
            }
            return Err(invalid("trajectory operator has a non-finite eigenvalue"));
        }
    }
    Err(invalid("trajectory Hermitian eigensolver did not converge"))
}
