// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Complex64, Error, Operator, invalid, norm, spectrum::diagonalize, squared};
use crate::simulation::{add, conjugate, multiply, scale};

type Bounds = (f64, f64);

pub(super) struct Observable<'a> {
    matrix: &'a [Complex64],
    offsets: Vec<usize>,
    bases: Vec<usize>,
    diagonal: bool,
    pub(super) real: Bounds,
    pub(super) imaginary: Option<Bounds>,
}

impl<'a> Observable<'a> {
    pub(super) fn new(dims: &[usize], operator: &Operator<'a>) -> Result<Self, Error> {
        let width = operator.modes.iter().map(|&mode| dims[mode]).product();
        let mut strides = Vec::with_capacity(dims.len());
        let mut dimension = 1;
        for levels in dims {
            strides.push(dimension);
            dimension *= levels;
        }
        let mut offsets = vec![0; width];
        let mut bases = Vec::with_capacity(dimension / width);
        for basis in 0..dimension {
            let (index, rest) = operator
                .modes
                .iter()
                .fold((0, basis), |(index, rest), &mode| {
                    let level = basis / strides[mode] % dims[mode];
                    (index * dims[mode] + level, rest - level * strides[mode])
                });
            if rest == 0 {
                offsets[index] = basis;
            }
            if index == 0 {
                bases.push(basis);
            }
        }

        let matrix = operator.matrix;
        let diagonal = is_diagonal(matrix, width);
        let mut real = Vec::with_capacity(matrix.len());
        let mut imaginary = Vec::with_capacity(matrix.len());
        for row in 0..width {
            for column in 0..width {
                let value = matrix[row * width + column];
                let transposed = matrix[column * width + row];
                let a = scale(value, 0.5);
                let b = scale(transposed, 0.5);
                real.push(add(a, conjugate(b)));
                imaginary.push(Complex64::new(a.imaginary + b.imaginary, b.real - a.real));
            }
        }
        let imaginary = if imaginary.iter().all(|entry| *entry == Complex64::default()) {
            None
        } else {
            Some(bounds(imaginary, width)?)
        };
        Ok(Self {
            matrix,
            offsets,
            bases,
            diagonal,
            real: bounds(real, width)?,
            imaginary,
        })
    }

    pub(super) fn sample(&self, ket: &[Complex64]) -> Complex64 {
        let width = self.offsets.len();
        let mut value = Complex64::default();
        for &base in &self.bases {
            for (row, &offset) in self.offsets.iter().enumerate() {
                let amplitude = ket[base + offset];
                if self.diagonal {
                    value = add(
                        value,
                        scale(self.matrix[row * (width + 1)], squared(amplitude)),
                    );
                } else {
                    let mut applied = Complex64::default();
                    for (column, &offset) in self.offsets.iter().enumerate() {
                        let element = self.matrix[row * width + column];
                        applied = add(applied, multiply(element, ket[base + offset]));
                    }
                    value = add(value, multiply(conjugate(amplitude), applied));
                }
            }
        }
        scale(value, norm(ket).recip())
    }
}

fn is_diagonal(matrix: &[Complex64], width: usize) -> bool {
    matrix
        .iter()
        .enumerate()
        .all(|(index, value)| index % (width + 1) == 0 || *value == Complex64::default())
}

fn bounds(matrix: Vec<Complex64>, width: usize) -> Result<Bounds, Error> {
    let values = if is_diagonal(&matrix, width) {
        matrix
            .iter()
            .step_by(width + 1)
            .map(|entry| entry.real)
            .collect()
    } else {
        diagonalize(matrix, width, false)?.0
    };
    let low = values.iter().copied().fold(f64::INFINITY, f64::min);
    let high = values.into_iter().fold(f64::NEG_INFINITY, f64::max);
    if (high - low).is_finite() {
        Ok((low, high))
    } else {
        Err(invalid(
            "trajectory expectation needs a finite operator range",
        ))
    }
}
