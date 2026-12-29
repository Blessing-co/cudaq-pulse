// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, fmt};

use serde_json::{Value, json};

use crate::formatting::write_python_tuple;

/// An invalid update-bus configuration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UpdateBusError(String);

impl fmt::Display for UpdateBusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UpdateBusError {}

/// Drive and readout lines whose updates share one controller bus.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/controller/UpdateBus.md")]
pub struct UpdateBus {
    drive_lines: Vec<i64>,
    readout_lines: Vec<i64>,
    cycles_per_update: i64,
}

impl UpdateBus {
    /// Validate the carrier lists and the controller cycles per update.
    pub fn new(
        drive_lines: Vec<i64>,
        readout_lines: Vec<i64>,
        cycles_per_update: i64,
    ) -> Result<Self, UpdateBusError> {
        for (field, lines) in [
            ("drive_lines", &drive_lines),
            ("readout_lines", &readout_lines),
        ] {
            if lines.iter().any(|&carrier| carrier < 0) {
                return Err(UpdateBusError(format!(
                    "UpdateBus.{field} holds carrier indices (ints >= 0), got {lines:?}"
                )));
            }
            if lines.iter().collect::<BTreeSet<_>>().len() != lines.len() {
                return Err(UpdateBusError(format!(
                    "UpdateBus.{field} lists a carrier twice: {lines:?}"
                )));
            }
        }
        if drive_lines.is_empty() && readout_lines.is_empty() {
            return Err(UpdateBusError("UpdateBus lists no lines".into()));
        }
        if cycles_per_update < 1 {
            return Err(UpdateBusError(format!(
                "UpdateBus.cycles_per_update must be an int of at least 1, got {cycles_per_update}"
            )));
        }
        Ok(Self {
            drive_lines,
            readout_lines,
            cycles_per_update,
        })
    }

    /// Carrier indices of the drive lines, in declaration order.
    #[doc = include_str!("../python_links/controller/UpdateBus/drive_lines.md")]
    pub fn drive_lines(&self) -> &[i64] {
        &self.drive_lines
    }

    /// Carrier indices of the readout lines, in declaration order.
    #[doc = include_str!("../python_links/controller/UpdateBus/readout_lines.md")]
    pub fn readout_lines(&self) -> &[i64] {
        &self.readout_lines
    }

    /// Number of controller cycles occupied by each update.
    #[doc = include_str!("../python_links/controller/UpdateBus/cycles_per_update.md")]
    pub fn cycles_per_update(&self) -> i64 {
        self.cycles_per_update
    }

    /// The bus in the quantum-system file format.
    #[doc = include_str!("../python_links/controller/UpdateBus/as_dict.md")]
    pub fn as_dict(&self) -> Value {
        json!({
            "drive_lines": self.drive_lines,
            "readout_lines": self.readout_lines,
            "cycles_per_update": self.cycles_per_update,
        })
    }
}

impl fmt::Display for UpdateBus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("UpdateBus(drive_lines=")?;
        write_python_tuple(f, self.drive_lines.iter())?;
        f.write_str(", readout_lines=")?;
        write_python_tuple(f, self.readout_lines.iter())?;
        write!(f, ", cycles_per_update={})", self.cycles_per_update)
    }
}

#[doc(hidden)]
pub fn update_bus_from_record(record: &Value) -> Result<UpdateBus, UpdateBusError> {
    let indices = |field: &str| -> Result<Vec<i64>, UpdateBusError> {
        serde_json::from_value(record[field].clone())
            .map_err(|error| UpdateBusError(format!("invalid update-bus {field}: {error}")))
    };
    let cycles = super::nonnegative_count(&record["cycles_per_update"])
        .and_then(|value| i64::try_from(value).ok())
        .ok_or_else(|| UpdateBusError("invalid update-bus cycles_per_update".into()))?;
    UpdateBus::new(indices("drive_lines")?, indices("readout_lines")?, cycles)
}
