// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::DriftedSystem;
use crate::{
    Error, Scheduled,
    simulation::{
        CpuProgramOptions, Dephasing, ReadoutMode, SimOptions, SimulationResult, SystemReceiver,
        simulate,
    },
    system::{PhysicalQudit, derive_spectrum, target::linear_drive_scale},
};

impl DriftedSystem<'_> {
    /// Simulate a calibrated schedule with the snapshot's drifted physical parameters.
    ///
    /// The compiled tones and schedule are used for every age. Drifted frame
    /// frequencies, exchange couplings, and scalar qudit parameters supply
    /// defaults for the corresponding simulation options. Dispersive IQ uses
    /// the snapshot's receivers unless [`SimOptions::iq_callbacks`] supplies models.
    pub fn simulate(
        &self,
        schedule: &Scheduled,
        options: &SimOptions<'_>,
    ) -> Result<SimulationResult, Error> {
        let base = &options.program;
        let couplings_changed = self.couplings != self.calibrated.couplings;
        if couplings_changed
            && self
                .couplings
                .iter()
                .zip(&self.calibrated.couplings)
                .any(|(truth, calibrated)| {
                    truth != calibrated
                        && self
                            .calibrated
                            .has_coupling_operator(calibrated.qudits[0], calibrated.qudits[1])
                })
        {
            return Err(invalid(
                "drift of a custom coupling operator's strength is unavailable",
            ));
        }
        let spectrum_changed = couplings_changed
            || self.changed(|left, right| {
                left.frequency != right.frequency || left.anharmonicity_hz != right.anharmonicity_hz
            });
        let frequency = if base.qudit_frequency_hz.is_empty() && spectrum_changed {
            let spectrum = derive_spectrum(
                self.calibrated.model(),
                &self.qudits,
                self.calibrated.exchange_couplings(&self.couplings),
                self.calibrated.dress,
            )
            .map_err(|error| invalid(error.to_string()))?;
            Some(self.carrier_values(|qudit| {
                Ok(spectrum
                    .frequency(qudit.index)
                    .expect("the spectrum was derived for these carriers"))
            })?)
        } else {
            None
        };
        let anharmonicity = self.override_values(
            base.anharmonicity_hz,
            |a, b| a.anharmonicity_hz != b.anharmonicity_hz,
            |qudit| Ok(qudit.anharmonicity_hz.unwrap_or_default()),
        )?;
        let t1 = self.override_values(
            base.t1_ns,
            |a, b| a.t1_us != b.t1_us,
            |qudit| decay(qudit, "T1", qudit.t1_us.as_f64()),
        )?;
        let t2 = match options.dephasing {
            Dephasing::Ramsey => self.override_values(
                base.t2_ns,
                |a, b| a.t2_star_us != b.t2_star_us,
                |qudit| decay(qudit, "T2*", qudit.t2_star_us.as_f64()),
            )?,
            Dephasing::HahnEcho if base.t2_ns.is_empty() => {
                let modes = if base.modes.is_empty() {
                    schedule.simulation_carriers()?
                } else {
                    base.modes.to_vec()
                };
                if modes.iter().any(|carrier| {
                    self.qudits
                        .get(carrier)
                        .zip(self.calibrated.qudits().get(carrier))
                        .is_some_and(|(truth, calibrated)| {
                            truth.t2_echo_us != calibrated.t2_echo_us
                        })
                }) {
                    Some(self.carrier_values(|qudit| {
                        if !modes.contains(&qudit.index) {
                            return Ok(0.0);
                        }
                        if qudit.t2_echo_us.is_null() {
                            return Err(invalid(format!(
                                "qudit {} has no Hahn-echo T2 to dephase at",
                                qudit.index
                            )));
                        }
                        decay(qudit, "Hahn-echo T2", qudit.t2_echo_us.as_f64())
                    })?)
                } else {
                    None
                }
            }
            Dephasing::HahnEcho => None,
        };
        let thermal = self.override_values(
            base.thermal_populations,
            |a, b| a.thermal_population != b.thermal_population,
            |qudit| Ok(qudit.thermal_population),
        )?;
        let drive = self.override_values(
            base.drive_scale_rad_per_ns,
            |a, b| a.drive != b.drive,
            |qudit| {
                linear_drive_scale(qudit)
                    .map(|value| value.unwrap_or(1.0))
                    .map_err(|error| invalid(error.to_string()))
            },
        )?;
        let couplings = (base.couplings.is_empty() && couplings_changed).then(|| {
            self.calibrated
                .exchange_couplings(&self.couplings)
                .filter(|coupling| coupling.strength_hz.is_some())
                .cloned()
                .collect::<Vec<_>>()
        });
        let program = CpuProgramOptions {
            qudit_frequency_hz: frequency.as_deref().unwrap_or(base.qudit_frequency_hz),
            anharmonicity_hz: anharmonicity.as_deref().unwrap_or(base.anharmonicity_hz),
            t1_ns: t1.as_deref().unwrap_or(base.t1_ns),
            t2_ns: t2.as_deref().unwrap_or(base.t2_ns),
            thermal_populations: thermal.as_deref().unwrap_or(base.thermal_populations),
            drive_scale_rad_per_ns: drive.as_deref().unwrap_or(base.drive_scale_rad_per_ns),
            couplings: couplings.as_deref().unwrap_or(base.couplings),
            ..*base
        };
        let mut receivers = Vec::new();
        if options.iq_callbacks.is_empty()
            && (options.iq
                || !options.handlers.is_empty()
                || !options.handlers_with_history.is_empty())
        {
            receivers.extend(self.qudits.values().filter_map(SystemReceiver::from_qudit));
        }
        let models: Vec<_> = receivers
            .iter()
            .map(|source| source.iq_model(&program, options.readout == ReadoutMode::ModelWithDecay))
            .collect();
        let iq_callbacks = if options.iq_callbacks.is_empty() {
            models.as_slice()
        } else {
            options.iq_callbacks
        };
        simulate(
            schedule,
            &SimOptions {
                program,
                iq_callbacks,
                ..*options
            },
        )
    }

    fn changed(&self, differs: impl Fn(&PhysicalQudit, &PhysicalQudit) -> bool) -> bool {
        self.qudits
            .iter()
            .any(|(id, truth)| differs(&self.calibrated.qudits()[id], truth))
    }

    fn override_values(
        &self,
        supplied: &[f64],
        differs: impl Fn(&PhysicalQudit, &PhysicalQudit) -> bool,
        read: impl Fn(&PhysicalQudit) -> Result<f64, Error>,
    ) -> Result<Option<Vec<f64>>, Error> {
        if !supplied.is_empty() || !self.changed(differs) {
            return Ok(None);
        }
        self.carrier_values(read).map(Some)
    }

    fn carrier_values(
        &self,
        read: impl Fn(&PhysicalQudit) -> Result<f64, Error>,
    ) -> Result<Vec<f64>, Error> {
        let last = self.qudits.last_key_value().map_or(0, |(&id, _)| id);
        let size = usize::try_from(last)
            .ok()
            .and_then(|id| id.checked_add(1))
            .ok_or_else(|| invalid("the drifted carrier table is too large"))?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(size)
            .map_err(|_| invalid("the drifted carrier table is too large"))?;
        values.resize(size, 0.0);
        for (&id, qudit) in &self.qudits {
            values[id as usize] = read(qudit)?;
        }
        Ok(values)
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidSimulationInput(message.into())
}

fn decay(qudit: &PhysicalQudit, kind: &str, microseconds: Option<f64>) -> Result<f64, Error> {
    microseconds.map(|value| value * 1000.0).ok_or_else(|| {
        invalid(format!(
            "drifted scalar {kind} cannot include a transition-specific decay on carrier {}",
            qudit.index
        ))
    })
}
