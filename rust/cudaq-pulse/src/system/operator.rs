// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fmt, sync::Arc};

use serde_json::Value;

use super::{
    CompileData, Coupling, Problem, ProblemKind, QuantumSystem, SystemError, derive_spectrum,
    dressing::complex_spectral_norm, tuning::CouplingControl,
};
use crate::{
    Error,
    simulation::{Complex64, MAX_PROGRAM_DIMENSION},
};

/// The two lowering matrices supplied to a custom coupling operator.
pub struct CouplingOperatorInput<'a> {
    /// Truncations in the order of the carriers in the coupling.
    pub levels: [usize; 2],
    /// Joint lowering matrices A ⊗ I and I ⊗ B in row-major order.
    /// The second carrier varies fastest in the joint basis.
    pub lowering: [&'a [Complex64]; 2],
}

type Operator = dyn Fn(CouplingOperatorInput<'_>) -> Result<Vec<Complex64>, Error> + Send + Sync;

#[derive(Clone)]
pub(crate) struct CustomCouplingOperator {
    pub(crate) index: usize,
    pub(crate) qudits: [i64; 2],
    pub(crate) strength_hz: Option<f64>,
    pub(crate) control: Option<CouplingControl>,
    pub(crate) evaluate: Arc<Operator>,
}

impl fmt::Debug for CustomCouplingOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomCouplingOperator")
            .field("qudits", &self.qudits)
            .field("strength_hz", &self.strength_hz)
            .finish_non_exhaustive()
    }
}

impl CustomCouplingOperator {
    pub(crate) fn matrix(&self, levels: [usize; 2]) -> Result<Vec<Complex64>, Error> {
        let [da, db] = levels;
        let invalid = Error::InvalidSimulationInput;
        let dim = da
            .checked_mul(db)
            .filter(|&dim| da >= 2 && db >= 2 && dim <= MAX_PROGRAM_DIMENSION)
            .ok_or_else(|| {
                invalid(format!(
                    "invalid CPU simulation dimensions for {da} and {db} levels"
                ))
            })?;
        let mut a = vec![Complex64::default(); dim * dim];
        let mut b = vec![Complex64::default(); dim * dim];
        for first in 0..da {
            for second in 0..db {
                let column = first * db + second;
                if first != 0 {
                    a[(column - db) * dim + column].real = (first as f64).sqrt();
                }
                if second != 0 {
                    b[(column - 1) * dim + column].real = (second as f64).sqrt();
                }
            }
        }
        let [first, second] = self.qudits;
        let where_ = format!("the operator of the coupling of qudits {first} and {second}");
        let matrix = (self.evaluate)(CouplingOperatorInput {
            levels,
            lowering: [&a, &b],
        })
        .map_err(|error| invalid(format!("{where_} failed: {error}")))?;
        if matrix.len() != dim * dim {
            return Err(invalid(format!(
                "{where_} gives {} entries; at {da} and {db} levels, it needs a {dim} x {dim} matrix",
                matrix.len(),
            )));
        }
        if matrix
            .iter()
            .any(|entry| !entry.real.is_finite() || !entry.imaginary.is_finite())
        {
            return Err(invalid(format!(
                "{where_} gives a matrix with a non-finite entry at {da} and {db} levels"
            )));
        }
        Ok(matrix)
    }

    pub(crate) fn level_changes(&self, levels: [usize; 2]) -> Result<Vec<[i64; 2]>, Error> {
        let matrix = self.matrix(levels)?;
        let scale = matrix
            .iter()
            .map(|entry| entry.real.abs().max(entry.imaginary.abs()))
            .fold(0.0_f64, f64::max);
        if scale == 0.0 {
            return Ok(Vec::new());
        }
        let [da, db] = levels;
        let dim = da * db;
        let mut groups = BTreeMap::new();
        for (index, entry) in matrix.into_iter().enumerate() {
            if entry == Complex64::default() {
                continue;
            }
            let (row, col) = (index / dim, index % dim);
            let (a, b) = (row / db, row % db);
            let (c, d) = (col / db, col % db);
            let (p, q) = (a as i64 - c as i64, b as i64 - d as i64);
            let rows = da - p.unsigned_abs() as usize;
            let cols = db - q.unsigned_abs() as usize;
            let block = groups
                .entry([p, q])
                .or_insert_with(|| vec![Complex64::default(); rows * cols]);
            block[a.min(c) * cols + b.min(d)] =
                Complex64::new(entry.real / scale, entry.imaginary / scale);
        }
        // Python keeps a level change if its reshuffled block has a
        // singular value larger than one trillionth of the largest.
        let mut strengths = Vec::with_capacity(groups.len());
        let mut largest = 0.0_f64;
        for ([p, q], block) in groups {
            let rows = da - p.unsigned_abs() as usize;
            let cols = db - q.unsigned_abs() as usize;
            let strength = complex_spectral_norm(&block, rows, cols)
                .map_err(|error| Error::InvalidSimulationInput(error.to_string()))?;
            largest = largest.max(strength);
            strengths.push(([p, q], strength));
        }
        Ok(strengths
            .into_iter()
            .filter_map(|(change, strength)| (strength > 1e-12 * largest).then_some(change))
            .collect())
    }
}

impl QuantumSystem {
    /// Copy an inline system with a custom operator on an existing pair.
    ///
    /// At each CPU simulation, the callback returns a row-major joint matrix
    /// O at the requested truncations. A coupling of strength g in hertz
    /// contributes 2πg(O + O†) in the carriers' rotating frames. Compilation
    /// uses the carrier tones with this pair's exchange omitted.
    /// A tabulated pair control modulates g on a baseband or pumped coupling line.
    pub fn with_coupling_operator(
        &self,
        mut qudits: [i64; 2],
        operator: impl Fn(CouplingOperatorInput<'_>) -> Result<Vec<Complex64>, Error>
        + Send
        + Sync
        + 'static,
    ) -> Result<Self, SystemError> {
        qudits.sort_unstable();
        let Some((index, coupling)) = self.couplings.iter().enumerate().find(|(_, coupling)| {
            let [a, b] = coupling.qudits;
            qudits == [a.min(b), a.max(b)]
        }) else {
            return Err(operator_problem(
                "couplings".into(),
                ProblemKind::Invalid,
                "a custom operator needs an existing coupling",
            ));
        };
        let path = format!("couplings[{index}].operator");
        if !matches!(self.compile_data, CompileData::Inline(_)) {
            return Err(operator_problem(
                path,
                ProblemKind::Unsupported,
                "custom coupling operators can be set on inline systems",
            ));
        }
        let [a, b] = qudits;
        if self.charge_coupling_hz(a, b).is_some() {
            return Err(operator_problem(
                path,
                ProblemKind::Invalid,
                "a coupling that states its own operator cannot give a charge coupling",
            ));
        }
        if self.model.cat().is_some() {
            return Err(operator_problem(
                path,
                ProblemKind::Unsupported,
                "custom operators currently support systems without a Cat model",
            ));
        }
        let mut system = self.clone();
        system.coupling_operators.insert(
            qudits,
            CustomCouplingOperator {
                index,
                qudits: coupling.qudits,
                strength_hz: coupling.strength_hz,
                control: self.coupling_control(a, b).cloned(),
                evaluate: Arc::new(operator),
            },
        );
        system.compile_data = CompileData::inline(derive_spectrum(
            &system.model,
            &system.qudits,
            system.exchange_couplings(&system.couplings),
            system.dress,
        )?);
        Ok(system)
    }

    /// Return system-file data when all coupling operators can be represented there.
    pub fn try_as_dict(&self) -> Result<Value, SystemError> {
        if let Some(operator) = self.coupling_operators.values().next() {
            return Err(operator_problem(
                format!("couplings[{}].operator", operator.index),
                ProblemKind::Unsupported,
                "the custom operator is a callback, which a system file cannot hold",
            ));
        }
        if let Some(control) = self.coupling_control_callbacks.values().next() {
            return Err(operator_problem(
                format!("couplings[{}].control", control.index),
                ProblemKind::Unsupported,
                "the coupling control is a callback, which a system file cannot hold",
            ));
        }
        Ok(self.as_dict())
    }

    pub(super) fn has_coupling_operator(&self, a: i64, b: i64) -> bool {
        self.coupling_operators.contains_key(&[a.min(b), a.max(b)])
    }

    pub(super) fn exchange_couplings<'a>(
        &'a self,
        couplings: &'a [Coupling],
    ) -> impl Iterator<Item = &'a Coupling> {
        couplings.iter().filter(|coupling| {
            let [a, b] = coupling.qudits;
            !self.has_coupling_operator(a, b)
        })
    }
}

fn operator_problem(path: String, kind: ProblemKind, message: &str) -> SystemError {
    SystemError::Definition(vec![Problem {
        path,
        kind,
        message: message.into(),
        value: None,
        fix: None,
    }])
}
