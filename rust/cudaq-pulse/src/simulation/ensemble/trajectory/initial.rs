// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::{
    DENSITY_EIGENVALUE_TOLERANCE, check_initial_density, check_initial_vector, thermal_weights,
};
use super::{Complex64, Error, Sampler, SimOptions, invalid, spectrum::diagonalize};

pub(super) enum Initial<'a> {
    Ket(&'a [Complex64]),
    Mixture(Mixture),
}

pub(super) struct Mixture {
    pub(super) weights: Vec<f64>,
    vectors: Vec<Complex64>,
}

impl<'a> Initial<'a> {
    pub(super) fn prepare(
        options: &SimOptions<'a>,
        dims: &[usize],
        dimension: usize,
    ) -> Result<Self, Error> {
        let density = options.program.initial_density;
        if let Some(ket) = options.initial_state_vector {
            if !density.is_empty() {
                return Err(invalid(
                    "specify an initial state vector or a density matrix",
                ));
            }
            check_initial_vector(ket, dimension)?;
            return Ok(Self::Ket(ket));
        }
        if density.is_empty() {
            return Ok(Self::Mixture(Mixture {
                weights: thermal_probabilities(options, dims, dimension)?,
                vectors: Vec::new(),
            }));
        }
        check_initial_density(density, dimension)?;
        let diagonal = density
            .iter()
            .enumerate()
            .all(|(index, entry)| index % (dimension + 1) == 0 || *entry == Complex64::default());
        let (mut weights, vectors) = if diagonal {
            (
                density
                    .iter()
                    .step_by(dimension + 1)
                    .map(|entry| entry.real)
                    .collect(),
                Vec::new(),
            )
        } else {
            diagonalize(density.to_vec(), dimension, true)?
        };
        if weights
            .iter()
            .any(|weight| *weight < -DENSITY_EIGENVALUE_TOLERANCE)
        {
            return Err(invalid(
                "initial density must have no eigenvalue below -0.001",
            ));
        }
        for weight in &mut weights {
            *weight = weight.max(0.0);
        }
        let total = weights.iter().sum::<f64>();
        if !(total > 0.0 && total.is_finite()) {
            return Err(invalid(
                "initial trajectory density needs a positive finite trace",
            ));
        }
        for weight in &mut weights {
            *weight /= total;
        }
        Ok(Self::Mixture(Mixture { weights, vectors }))
    }

    pub(super) fn draw(&self, random: &mut Sampler) -> Result<Vec<Complex64>, Error> {
        let dimension = match self {
            Self::Ket(ket) => ket.len(),
            Self::Mixture(mixture) => mixture.weights.len(),
        };
        let mut ket = Vec::new();
        ket.try_reserve_exact(dimension)
            .map_err(|_| invalid("trajectory state exceeds the available storage"))?;
        match self {
            Self::Ket(initial) => ket.extend_from_slice(initial),
            Self::Mixture(mixture) => {
                ket.resize(dimension, Complex64::default());
                mixture.state(random.draw(&mixture.weights), &mut ket);
            }
        }
        Ok(ket)
    }
}

impl Mixture {
    pub(super) fn state(&self, index: usize, ket: &mut [Complex64]) {
        if self.vectors.is_empty() {
            ket.fill(Complex64::default());
            ket[index].real = 1.0;
        } else {
            let dimension = ket.len();
            for (entry, column) in ket
                .iter_mut()
                .zip(self.vectors[index..].iter().step_by(dimension))
            {
                *entry = *column;
            }
        }
    }
}

fn thermal_probabilities(
    options: &SimOptions<'_>,
    dims: &[usize],
    dimension: usize,
) -> Result<Vec<f64>, Error> {
    let thermal = options.program.thermal_populations;
    let mut populations = Vec::new();
    populations
        .try_reserve_exact(dimension)
        .map_err(|_| invalid("trajectory populations exceed the available storage"))?;
    if thermal.is_empty() {
        populations.resize(dimension, 0.0);
        populations[0] = 1.0;
        return Ok(populations);
    }
    let weights: Vec<_> = dims
        .iter()
        .zip(options.program.modes)
        .map(|(&levels, &carrier)| {
            thermal_weights(
                levels,
                thermal.get(carrier as usize).copied().unwrap_or(0.0),
            )
        })
        .collect();
    for basis in 0..dimension {
        let mut index = basis;
        let mut probability = 1.0;
        for weights in &weights {
            probability *= weights[index % weights.len()];
            index /= weights.len();
        }
        populations.push(probability);
    }
    Ok(populations)
}
