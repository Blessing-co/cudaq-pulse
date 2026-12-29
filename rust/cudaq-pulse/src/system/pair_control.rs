// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    fmt,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Arc,
};

use super::{CompileData, Problem, ProblemKind, QuantumSystem, SystemError};
use crate::{Error, simulation::Complex64};

/// Envelope samples supplied to a CPU coupling control callback.
#[derive(Clone, Copy, Debug)]
pub enum CouplingControlSamples<'a> {
    /// A real baseband envelope or the real zero used for the idle rate.
    Baseband(&'a [f64]),
    /// Complex envelope samples of a waveform played on the pump tone.
    Pump(&'a [Complex64]),
}

type Control = dyn Fn(CouplingControlSamples<'_>) -> Result<Vec<Complex64>, Error> + Send + Sync;

#[derive(Clone)]
pub(crate) struct PairControlCallback {
    pub(crate) index: usize,
    pub(crate) carriers: [i64; 2],
    evaluate: Arc<Control>,
}

impl fmt::Debug for PairControlCallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairControlCallback")
            .field("carriers", &self.carriers)
            .finish_non_exhaustive()
    }
}

impl PairControlCallback {
    pub(crate) fn rates(
        &self,
        samples: CouplingControlSamples<'_>,
    ) -> Result<Vec<Complex64>, Error> {
        let invalid = |detail: &str| {
            Error::InvalidSimulationInput(format!(
                "control of the coupling of qudits {} and {} {detail}",
                self.carriers[0], self.carriers[1]
            ))
        };
        let given = catch_unwind(AssertUnwindSafe(|| (self.evaluate)(samples)))
            .map_err(|_| invalid("panicked"))??;
        let count = match samples {
            CouplingControlSamples::Baseband(samples) => samples.len(),
            CouplingControlSamples::Pump(samples) => samples.len(),
        };
        if given.len() != count {
            return Err(invalid("must give one rate per sample"));
        }
        if given
            .iter()
            .any(|z| !z.real.is_finite() || !z.imaginary.is_finite())
        {
            return Err(invalid("must give finite rates"));
        }
        Ok(given)
    }

    pub(crate) fn idle(&self) -> Result<Complex64, Error> {
        Ok(self.rates(CouplingControlSamples::Baseband(&[0.0]))?[0])
    }
}

impl QuantumSystem {
    /// Copy an inline system with a callable control for an existing pair.
    ///
    /// A callback receives the waveform samples for a CPU evolution interval
    /// and returns one absolute rate in Hz per sample. The simulator subtracts
    /// the rate at real amplitude zero. Baseband drives require real rates.
    /// Pump drives can return complex rates whose phase affects the sideband.
    ///
    /// The callback is kept in memory and is evaluated synchronously.
    pub fn with_coupling_control_callback(
        &self,
        [a, b]: [i64; 2],
        evaluate: impl Fn(CouplingControlSamples<'_>) -> Result<Vec<Complex64>, Error>
        + Send
        + Sync
        + 'static,
    ) -> Result<Self, SystemError> {
        let key = [a.min(b), a.max(b)];
        let Some((index, coupling)) = self
            .couplings
            .iter()
            .enumerate()
            .find(|(_, coupling)| coupling.qudits == [a, b] || coupling.qudits == [b, a])
        else {
            return Err(SystemError::Definition(vec![Problem {
                path: "couplings".into(),
                kind: ProblemKind::Invalid,
                message: "a control callback needs an existing coupling".into(),
                value: None,
                fix: None,
            }]));
        };
        let problem = |kind, message| {
            SystemError::Definition(vec![Problem {
                path: format!("couplings[{index}].control"),
                kind,
                message,
                value: None,
                fix: None,
            }])
        };
        if !matches!(self.compile_data, CompileData::Inline(_)) {
            return Err(problem(
                ProblemKind::Unsupported,
                "control callbacks can be set on inline systems".into(),
            ));
        }
        if self.charge_coupling_hz(a, b).is_some() {
            return Err(problem(
                ProblemKind::Invalid,
                "a pair cannot have a control callback and a charge coupling".into(),
            ));
        }
        let control = PairControlCallback {
            index,
            carriers: coupling.qudits,
            evaluate: Arc::new(evaluate),
        };
        if let Some(strength) = coupling.strength_hz {
            let idle = control
                .idle()
                .map_err(|error| problem(ProblemKind::Invalid, error.to_string()))?;
            if (idle.real - strength).hypot(idle.imaginary) > 1.0 {
                return Err(problem(
                    ProblemKind::Invalid,
                    format!(
                        "control(0) gives {:?} Hz and the idle strength is {strength} Hz; make them agree within 1 Hz",
                        idle
                    ),
                ));
            }
        }
        let mut system = self.clone();
        system.tuning_curves.controls.remove(&key);
        if let Some(operator) = system.coupling_operators.get_mut(&key) {
            operator.control = None;
        }
        system.coupling_control_callbacks.insert(key, control);
        Ok(system)
    }

    pub(super) fn has_pair_control(&self, a: i64, b: i64) -> bool {
        self.coupling_control(a, b).is_some()
            || self
                .coupling_control_callbacks
                .contains_key(&[a.min(b), a.max(b)])
    }
}
