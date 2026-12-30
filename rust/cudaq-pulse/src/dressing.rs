// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frontend types and adapters for spectral calculations.

use std::fmt;

use cudaq_pulse_spectra::{FloatSum, Ladder, Matrix, gram_spectral_norm};

use super::PhysicalQudit;
use crate::{formatting::PythonFloat, simulation::Complex64};

pub(super) use cudaq_pulse_spectra::{
    BareQudit, Exchange, Spectrum, SpectrumError, TRANSMON_CHARGE_STATES, exchange_zz_hz,
    float_sum, transmon_charge_data, transmon_energies, transmon_idle_zz,
    transmon_pair_hamiltonian, transmon_pair_spectrum, transmon_pair_splitting,
    transmon_transition, transmon_tuning,
};
pub(crate) use cudaq_pulse_spectra::{
    dressed_second_level, noise_coordinates, project_layout_anharmonicities,
    project_layout_frequencies,
};

/// Frequency of a qudit or readout, as stated in a system file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Frequency {
    /// An absolute frequency in hertz.
    Absolute(f64),
    /// An offset from the common system reference, in hertz.
    #[doc = include_str!("python_links/system/Frequency/Offset.md")]
    Offset(f64),
    /// A private carrier which the system does not state.
    OwnCarrier,
}

impl Frequency {
    /// The frequency value used by the compiler in its spectral tables.
    pub fn compiler_hz(self) -> f64 {
        match self {
            Self::Absolute(hz) | Self::Offset(hz) => hz,
            Self::OwnCarrier => 0.0,
        }
    }
}

impl fmt::Display for Frequency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Absolute(hz) => PythonFloat(hz).fmt(f),
            Self::Offset(hz) => write!(f, "Offset({})", PythonFloat(hz)),
            Self::OwnCarrier => f.write_str("None"),
        }
    }
}

/// The model assigned to a Rust quantum system.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelKind {
    /// A cat-state storage oscillator with a lossy buffer.
    Cat,
    /// A generic system with no model-specific coupling operator.
    Generic,
    /// Neutral atoms with configurable internal levels.
    NeutralAtom,
    /// Oscillators with a harmonic or anharmonic ladder and exchange coupling.
    Oscillator,
    /// Transmons with an anharmonic ladder and exchange coupling.
    Transmon,
}

impl ModelKind {
    /// The level count when the system does not specify one for this qudit.
    pub fn default_levels(self) -> usize {
        match self {
            Self::Generic | Self::NeutralAtom => 2,
            Self::Cat | Self::Oscillator | Self::Transmon => 3,
        }
    }

    pub(super) fn spectral_ladder(self) -> Ladder {
        match self {
            Self::Generic | Self::NeutralAtom => Ladder::Harmonic,
            Self::Cat | Self::Oscillator => Ladder::Oscillator,
            Self::Transmon => Ladder::Transmon,
        }
    }
}

pub(super) fn bare_qudit(qudit: &PhysicalQudit, levels: usize) -> BareQudit {
    let frequency_hz = match qudit.frequency {
        Frequency::Absolute(hz) | Frequency::Offset(hz) => Some(hz),
        Frequency::OwnCarrier => None,
    };
    BareQudit {
        frequency_hz,
        anharmonicity_hz: qudit.anharmonicity_hz,
        levels,
    }
}

pub(super) fn complex_spectral_norm(
    values: &[Complex64],
    rows: usize,
    columns: usize,
) -> Result<f64, SpectrumError> {
    if rows.min(columns) == 1 {
        return Ok(float_sum(
            values
                .iter()
                .map(|z| z.real * z.real + z.imaginary * z.imaginary),
        )
        .sqrt());
    }
    // The smaller Gram matrix has the same nonzero singular values
    // squared. Its real representation repeats the Hermitian eigenvalues.
    let n = rows.min(columns);
    let width = rows.max(columns);
    let at = |r, c| {
        if rows <= columns {
            values[r * columns + c]
        } else {
            values[c * columns + r]
        }
    };
    let mut gram = Matrix::zeros(2 * n)?;
    for r in 0..n {
        for c in r..n {
            let mut real = FloatSum::default();
            let mut imaginary = FloatSum::default();
            for i in 0..width {
                let (a, b) = (at(r, i), at(c, i));
                real.add(a.real * b.real + a.imaginary * b.imaginary);
                imaginary.add(a.imaginary * b.real - a.real * b.imaginary);
            }
            let (re, im) = (real.result(), imaginary.result());
            for base in [0, n] {
                gram[(base + r, base + c)] = re;
                gram[(base + c, base + r)] = re;
            }
            gram[(r, n + c)] = -im;
            gram[(n + c, r)] = -im;
            gram[(c, n + r)] = im;
            gram[(n + r, c)] = im;
        }
    }
    gram_spectral_norm(gram)
}
