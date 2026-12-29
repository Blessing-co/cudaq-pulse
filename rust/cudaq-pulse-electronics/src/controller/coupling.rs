// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

use super::{LineError, nonnegative_count};
use crate::formatting::{PythonFloat, PythonTuple};

/// Output and timing limits specific to a controller's coupling line.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct CouplingLineOptions {
    /// Device amplitude per output volt. A negative scale reverses the sign.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("../python_links/controller/CouplingLineOptions/amplitude_per_volt.md")]
    pub amplitude_per_volt: Option<f64>,
    /// Maximum absolute output voltage.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("../python_links/controller/CouplingLineOptions/max_volts.md")]
    pub max_volts: Option<f64>,
    /// Maximum rate of voltage change per nanosecond.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("../python_links/controller/CouplingLineOptions/max_volts_per_ns.md")]
    pub max_volts_per_ns: Option<f64>,
    /// Output delay in nanoseconds.
    #[serde(skip_serializing_if = "super::is_zero")]
    #[doc = include_str!("../python_links/controller/CouplingLineOptions/delay_ns.md")]
    pub delay_ns: f64,
    /// Override of the controller's sample rate, in gigahertz.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("../python_links/controller/CouplingLineOptions/sample_rate_ghz.md")]
    pub sample_rate_ghz: Option<f64>,
    /// Controller cycles in one timestep on this line.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_count"
    )]
    #[doc = include_str!("../python_links/controller/CouplingLineOptions/cycles_per_timestep.md")]
    pub cycles_per_timestep: Option<u64>,
    /// Minimum idle cycles between pulses.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_count"
    )]
    #[doc = include_str!("../python_links/controller/CouplingLineOptions/min_idle_cycles.md")]
    pub min_idle_cycles: Option<u64>,
    /// Minimum pulse duration in controller cycles.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_count"
    )]
    #[doc = include_str!("../python_links/controller/CouplingLineOptions/min_pulse_cycles.md")]
    pub min_pulse_cycles: Option<u64>,
    /// Maximum pulse duration in controller cycles.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_count"
    )]
    #[doc = include_str!("../python_links/controller/CouplingLineOptions/max_pulse_cycles.md")]
    pub max_pulse_cycles: Option<u64>,
    /// Number of samples in the line's own waveform memory.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_count"
    )]
    #[doc = include_str!("../python_links/controller/CouplingLineOptions/waveform_memory_samples.md")]
    pub waveform_memory_samples: Option<u64>,
}

fn optional_count<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<u64>, D::Error> {
    let entry = Option::<Value>::deserialize(deserializer)?;
    entry
        .as_ref()
        .map(|value| {
            nonnegative_count(value)
                .ok_or_else(|| serde::de::Error::custom("expected a nonnegative integer"))
        })
        .transpose()
}

/// A physical baseband output that reaches a tuning or coupling control.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/controller/CouplingLine.md")]
pub struct CouplingLine {
    qudits: Vec<i64>,
    options: CouplingLineOptions,
}

impl CouplingLine {
    /// Define a coupling line. Carrier order is normalized to ascending order.
    pub fn new(
        qudits: impl IntoIterator<Item = i64>,
        options: CouplingLineOptions,
    ) -> Result<Self, LineError> {
        let mut qudits = qudits.into_iter().collect::<Vec<_>>();
        qudits.sort_unstable();
        if qudits.is_empty() || qudits[0] < 0 || qudits.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(LineError(
                "a coupling line needs distinct nonnegative qudit indices".into(),
            ));
        }
        if options
            .amplitude_per_volt
            .is_some_and(|scale| !scale.is_finite() || scale == 0.0)
        {
            return Err(LineError(
                "amplitude_per_volt must be finite and nonzero".into(),
            ));
        }
        for (field, value) in [
            ("max_volts", options.max_volts),
            ("max_volts_per_ns", options.max_volts_per_ns),
        ] {
            if value.is_some_and(|value| {
                !value.is_finite() || value <= 0.0 || options.amplitude_per_volt.is_none()
            }) {
                return Err(LineError(format!(
                    "{field} must be positive and finite and requires amplitude_per_volt"
                )));
            }
        }
        if !options.delay_ns.is_finite() || options.delay_ns < 0.0 {
            return Err(LineError("delay_ns must be nonnegative and finite".into()));
        }
        if options
            .sample_rate_ghz
            .is_some_and(|rate| !rate.is_finite() || rate <= 0.0)
        {
            return Err(LineError(
                "sample_rate_ghz must be positive and finite".into(),
            ));
        }
        for (field, value) in [
            ("cycles_per_timestep", options.cycles_per_timestep),
            ("max_pulse_cycles", options.max_pulse_cycles),
            ("waveform_memory_samples", options.waveform_memory_samples),
        ] {
            if value == Some(0) {
                return Err(LineError(format!("{field} must be a positive integer")));
            }
        }
        if options
            .max_pulse_cycles
            .is_some_and(|max| options.min_pulse_cycles.is_some_and(|min| max < min))
        {
            return Err(LineError(
                "max_pulse_cycles must be at least min_pulse_cycles".into(),
            ));
        }
        Ok(Self { qudits, options })
    }

    /// Read a coupling line from its system-file record.
    pub fn from_dict(data: &Value) -> Result<Self, LineError> {
        let mut record = data
            .as_object()
            .cloned()
            .ok_or_else(|| LineError("expected a coupling line record".into()))?;
        let qudits = record
            .remove("qudits")
            .ok_or_else(|| LineError("missing coupling-line qudits".into()))?;
        let qudits = Vec::<i64>::deserialize(qudits)?;
        Self::new(
            qudits,
            CouplingLineOptions::deserialize(Value::Object(record))?,
        )
    }

    /// Carriers reached by the line, in ascending order.
    #[doc = include_str!("../python_links/controller/CouplingLine/qudits.md")]
    pub fn qudits(&self) -> &[i64] {
        &self.qudits
    }

    /// Output limits and timing overrides for this line.
    pub fn options(&self) -> CouplingLineOptions {
        self.options
    }

    /// Write the line as a system-file record.
    pub fn as_dict(&self) -> Value {
        let mut data = json!(self.options);
        data["qudits"] = json!(self.qudits);
        data
    }
}

impl fmt::Display for CouplingLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CouplingLine(")?;
        if let [qudit] = self.qudits.as_slice() {
            write!(f, "{qudit}")?;
        } else {
            write!(f, "{}", PythonTuple(&self.qudits))?;
        }
        let values = json!(self.options);
        for (name, value) in values.as_object().expect("coupling line options record") {
            if value.is_f64() {
                write!(f, ", {name}={}", PythonFloat(value.as_f64().unwrap()))?;
            } else {
                write!(f, ", {name}={value}")?;
            }
        }
        f.write_str(")")
    }
}
