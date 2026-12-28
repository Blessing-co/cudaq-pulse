// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Published transmon system calibration data.

use std::sync::LazyLock;

use serde_json::{Value, json};

use super::{MeasurementCalibration, QuantumSystem, SystemError, reader};

#[path = "transmon/surface17.rs"]
mod surface17;

/// Calibration selection for [`transmon_surface17`].
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub enum Surface17Calibration<'a> {
    /// The shipped measurement calibration.
    #[default]
    Shipped,
    /// The published device values without a measurement calibration.
    Published,
    /// Apply a selected measurement run to the shipped device.
    Measurement(&'a MeasurementCalibration),
}

/// Construct the Surface17 system of Krinner et al. with the selected calibration.
///
/// Use [`MeasurementCalibration::load`] to select a run from a shipped name
/// or a calibration file, or [`MeasurementCalibration::from_dict`] for inline data.
///
/// ```
/// use cudaq_pulse::system::{MeasurementCalibration, Surface17Calibration, transmon_surface17};
///
/// # fn main() -> Result<(), cudaq_pulse::system::SystemError> {
/// let measurement = MeasurementCalibration::load(None, Some("2025-flux-tuning"))?;
/// let system = transmon_surface17(Surface17Calibration::Measurement(&measurement))?;
/// assert_eq!(system.layout().len(), 17);
/// # Ok(())
/// # }
/// ```
#[doc = include_str!("../python_links/system/transmon_surface17.md")]
pub fn transmon_surface17(
    calibration: Surface17Calibration<'_>,
) -> Result<QuantumSystem, SystemError> {
    match calibration {
        Surface17Calibration::Shipped => QuantumSystem::from_spec("transmon_surface17"),
        Surface17Calibration::Published => {
            static DESCRIPTION: LazyLock<Value> = LazyLock::new(|| {
                let mut data: Value = serde_json::from_str(include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../tests/parity/systems/surface17-inline.json"
                )))
                .expect("the published Surface17 fixture is valid JSON");
                data.as_object_mut()
                    .expect("the published Surface17 fixture is a system dictionary")
                    .remove("written_by");
                data
            });
            QuantumSystem::from_dict(&DESCRIPTION)
        }
        Surface17Calibration::Measurement(calibration) if calibration.is_shipped() => {
            QuantumSystem::from_dict(&json!({
                "name": "transmon_surface17",
                "calibration": calibration.name(),
                "measurement_run": calibration.measurement_run(),
            }))
        }
        Surface17Calibration::Measurement(calibration) => {
            reader::read_with_measurement(&json!({"name": "transmon_surface17"}), calibration)
        }
    }
}

/// The eight CZ layers of the Surface17 error-correction cycle.
/// Each pair lists the auxiliary carrier first. The first four layers
/// measure Z stabilizers and the final four measure X stabilizers.
#[doc = include_str!("../python_links/system/transmon/CZ_LAYERS.md")]
pub const CZ_LAYERS: [[[i64; 2]; 3]; 8] = surface17::CZ_LAYERS;

/// The published Surface17 flux CZ as a Pulse MLIR definition named `cz`.
/// Attach it with [`super::QuantumSystem::replace_mlir_definitions`].
#[doc = include_str!("../python_links/system/transmon/transmon_surface17_flux_cz.md")]
pub const fn transmon_surface17_flux_cz() -> &'static str {
    surface17::FLUX_CZ
}
