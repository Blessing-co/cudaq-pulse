// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller configuration types and record validation.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

mod acquisition;
mod coupling;
#[doc(hidden)]
pub mod file;
mod line_display;
mod lines;
mod operation_class;
mod settings;
mod update_bus;

#[doc(hidden)]
pub use acquisition::{return_delay_file_value, return_delays_ns};
pub use coupling::{CouplingLine, CouplingLineOptions};
pub use lines::{
    DriveLine, DriveLineOptions, LineError, LineOptions, ReadoutLine, ReadoutReturnDelay,
    ReadoutSource,
};
#[doc(hidden)]
pub use lines::{line_error, readout_drive_field_default};
pub use operation_class::OpClass;
pub use settings::{Capability, ControllerSettings, PeerLatency};
#[doc(hidden)]
pub use update_bus::update_bus_from_record;
pub use update_bus::{UpdateBus, UpdateBusError};

#[doc(hidden)]
pub fn nonnegative_count(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| {
        let cycles = value.as_f64()?;
        (cycles >= 0.0 && cycles < u64::MAX as f64 && cycles.fract() == 0.0)
            .then_some(cycles as u64)
    })
}

/// Which lines share a controller's waveform storage.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[doc = include_str!("python_links/controller/WaveformMemoryScope.md")]
pub enum WaveformMemoryScope {
    /// Each line has its own waveform memory.
    #[default]
    PerLine,
    /// One memory serves all lines and stores each shared waveform once.
    Shared,
}

#[doc(hidden)]
pub fn waveform_memory_scope(value: &Value) -> Option<WaveformMemoryScope> {
    WaveformMemoryScope::deserialize(value).ok()
}

impl fmt::Display for WaveformMemoryScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::PerLine => "per_line",
            Self::Shared => "shared",
        })
    }
}

#[doc(hidden)]
pub fn is_zero(value: &f64) -> bool {
    *value == 0.0
}
