// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Value, json};

use super::acquisition::{return_delay_file_value, return_delays_ns};

/// Common configuration of the physical lines in a controller.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub struct LineOptions {
    /// Output delay in nanoseconds.
    #[serde(skip_serializing_if = "super::is_zero")]
    #[doc = include_str!("../python_links/controller/LineOptions/delay_ns.md")]
    pub delay_ns: f64,
    /// Maximum tones the physical line can play simultaneously, one by default.
    #[serde(skip_serializing_if = "is_one")]
    #[doc = include_str!("../python_links/controller/LineOptions/max_concurrent_tones.md")]
    pub max_concurrent_tones: usize,
    /// Name used to select this line within the control system.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("../python_links/controller/LineOptions/name.md")]
    pub name: Option<String>,
    /// Levels addressed by this line, ordered from lower to upper.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("../python_links/controller/LineOptions/transition.md")]
    pub transition: Option<[usize; 2]>,
    /// The line's instruction capacity, overriding the controller default.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("../python_links/controller/LineOptions/max_instructions.md")]
    pub max_instructions: Option<u64>,
}

impl Default for LineOptions {
    fn default() -> Self {
        Self {
            delay_ns: 0.0,
            max_concurrent_tones: 1,
            name: None,
            transition: None,
            max_instructions: None,
        }
    }
}

fn is_one(value: &usize) -> bool {
    *value == 1
}

/// A readout line that can supply feedback to a drive, identified within the system.
#[derive(Clone, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(untagged)]
pub enum ReadoutSource {
    /// Select an explicitly named line.
    Name(String),
    /// Select the readout line of a carrier.
    Qudit(i64),
}

/// Settings for a controller's physical drive line.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub struct DriveLineOptions {
    /// Settings shared by drive and readout lines.
    #[serde(flatten)]
    pub line: LineOptions,
    /// Play one tone that reaches every qudit assigned to the line.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    #[doc = include_str!("../python_links/controller/DriveLineOptions/broadcast.md")]
    pub broadcast: bool,
    /// The initial frequency of a broadcast tone in hertz, if explicitly set.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("../python_links/controller/DriveLineOptions/frequency_hz.md")]
    pub frequency_hz: Option<f64>,
    /// The transition's Rabi rate in radians per nanosecond at full amplitude.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("../python_links/controller/DriveLineOptions/amplitude_scale_rad_per_ns.md")]
    pub amplitude_scale_rad_per_ns: Option<f64>,
    /// Override the controller's envelope slew limit. Positive infinity disables it.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "limit")]
    #[doc = include_str!("../python_links/controller/DriveLineOptions/max_slew_per_ns.md")]
    pub max_slew_per_ns: Option<f64>,
    /// Override the controller's frequency offset limit in hertz. Positive infinity disables it.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "limit")]
    #[doc = include_str!("../python_links/controller/DriveLineOptions/max_frequency_offset_hz.md")]
    pub max_frequency_offset_hz: Option<f64>,
    /// Reach qudits while a move line carries them.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    #[doc = include_str!("../python_links/controller/DriveLineOptions/reaches_moving.md")]
    pub reaches_moving: bool,
    /// Restrict which readouts measured branches may read. An empty list permits none.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[doc = include_str!("../python_links/controller/DriveLineOptions/feedback_from.md")]
    pub feedback_from: Option<Vec<ReadoutSource>>,
    /// Line-specific calibration entries in the quantum-system file format.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub calibrations: Vec<Value>,
}

/// The round-trip readout delay specified on a physical line.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum ReadoutReturnDelay {
    /// One delay in nanoseconds for the entire line.
    Uniform(f64),
    /// Delays in nanoseconds by carrier. Unlisted carriers have zero return delay.
    PerQudit(BTreeMap<i64, f64>),
}

/// Invalid physical line settings.
#[derive(Debug)]
pub struct LineError(pub(super) String);

#[doc(hidden)]
pub fn line_error(message: String) -> LineError {
    LineError(message)
}

impl fmt::Display for LineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for LineError {}

impl From<serde_json::Error> for LineError {
    fn from(error: serde_json::Error) -> Self {
        Self(error.to_string())
    }
}

/// A physical drive output described by a controller configuration.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/controller/DriveLine.md")]
pub struct DriveLine {
    qudits: Vec<i64>,
    options: DriveLineOptions,
}

impl DriveLine {
    /// Define the line for one or more carriers, in system-file order.
    pub fn new(
        qudits: impl IntoIterator<Item = i64>,
        mut options: DriveLineOptions,
    ) -> Result<Self, LineError> {
        let qudits = qudits.into_iter().collect::<Vec<_>>();
        validate_line(&qudits, &options.line)?;
        if options.broadcast && (qudits.len() < 2 || options.line.max_concurrent_tones != 1) {
            return Err(invalid(
                "a broadcast line reaches several qudits with one tone",
            ));
        }
        if options
            .frequency_hz
            .is_some_and(|hz| !options.broadcast || !hz.is_finite() || hz <= 0.0)
        {
            return Err(invalid(
                "frequency_hz must be finite and positive on a broadcast line",
            ));
        }
        if options
            .amplitude_scale_rad_per_ns
            .is_some_and(|scale| !scale.is_finite() || scale <= 0.0)
        {
            return Err(invalid(
                "amplitude_scale_rad_per_ns must be finite and positive",
            ));
        }
        if options
            .max_slew_per_ns
            .is_some_and(|limit| limit.is_nan() || limit <= 0.0)
        {
            return Err(invalid("max_slew_per_ns must be positive"));
        }
        if options
            .max_frequency_offset_hz
            .is_some_and(|limit| limit.is_nan() || limit < 0.0)
        {
            return Err(invalid("max_frequency_offset_hz must be 0 or more"));
        }
        if let Some(sources) = &mut options.feedback_from {
            if sources
                .iter()
                .any(|source| matches!(source, ReadoutSource::Qudit(qudit) if *qudit < 0))
            {
                return Err(invalid("feedback_from carrier indices must be 0 or more"));
            }
            let mut seen = BTreeSet::new();
            sources.retain(|source| seen.insert(source.clone()));
        }
        Ok(Self { qudits, options })
    }

    /// Read a carrier index or physical drive record from a system file.
    pub fn from_dict(data: &Value) -> Result<Self, LineError> {
        parse_line(data, DRIVE_FIELDS, |qudits, record| {
            Self::new(qudits, DriveLineOptions::deserialize(record)?)
        })
    }

    /// Return the sole carrier of a dedicated line.
    #[doc = include_str!("../python_links/controller/DriveLine/qudit.md")]
    pub fn qudit(&self) -> Option<i64> {
        match self.qudits() {
            [qudit] => Some(*qudit),
            _ => None,
        }
    }

    /// The carriers the line reaches.
    #[doc = include_str!("../python_links/controller/DriveLine/qudits.md")]
    pub fn qudits(&self) -> &[i64] {
        &self.qudits
    }

    /// The validated settings, including defaults.
    pub fn options(&self) -> &DriveLineOptions {
        &self.options
    }

    /// Write the equivalent system-file record, omitting default settings.
    pub fn as_dict(&self) -> Value {
        write_line(
            &self.qudits,
            serde_json::to_value(&self.options).expect("validated drive line options serialize"),
        )
    }
}

/// A physical readout line described by a controller configuration.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/controller/ReadoutLine.md")]
pub struct ReadoutLine {
    qudits: Vec<i64>,
    options: LineOptions,
    return_delay_ns: BTreeMap<i64, f64>,
}

impl ReadoutLine {
    /// Define the line for one or more carriers, in system-file order.
    pub fn new(
        qudits: impl IntoIterator<Item = i64>,
        options: LineOptions,
        return_delay_ns: Option<ReadoutReturnDelay>,
    ) -> Result<Self, LineError> {
        let delays = return_delay_ns
            .as_ref()
            .map(serde_json::to_value)
            .transpose()?;
        Self::with_delays(qudits.into_iter().collect(), options, delays.as_ref())
    }

    fn with_delays(
        qudits: Vec<i64>,
        options: LineOptions,
        delays: Option<&Value>,
    ) -> Result<Self, LineError> {
        validate_line(&qudits, &options)?;
        let return_delay_ns =
            return_delays_ns(delays, &qudits).map_err(|(_, error)| invalid(error))?;
        Ok(Self {
            qudits,
            options,
            return_delay_ns,
        })
    }

    /// Read a carrier index or physical readout record from a system file.
    pub fn from_dict(data: &Value) -> Result<Self, LineError> {
        parse_line(data, READOUT_FIELDS, |qudits, record| {
            let fields = record.as_object().expect("a line record is an object");
            let shared = fields.contains_key("qudits");
            for (field, value) in fields {
                if readout_drive_field_default(field, value, shared) == Some(false) {
                    return Err(LineError(format!("unknown line field {field:?}")));
                }
            }
            Self::with_delays(
                qudits,
                LineOptions::deserialize(record)?,
                record.get("return_delay_ns"),
            )
        })
    }

    /// Return the sole carrier of a dedicated line.
    #[doc = include_str!("../python_links/controller/ReadoutLine/qudit.md")]
    pub fn qudit(&self) -> Option<i64> {
        match self.qudits() {
            [qudit] => Some(*qudit),
            _ => None,
        }
    }

    /// The carriers the line reaches.
    #[doc = include_str!("../python_links/controller/ReadoutLine/qudits.md")]
    pub fn qudits(&self) -> &[i64] {
        &self.qudits
    }

    /// The validated settings, including defaults.
    pub fn options(&self) -> &LineOptions {
        &self.options
    }

    /// Shared readout lines play separate probe tones for their carriers.
    #[doc = include_str!("../python_links/controller/ReadoutLine/broadcast.md")]
    pub const fn broadcast(&self) -> bool {
        false
    }

    /// A readout line has no line-wide broadcast frequency override.
    #[doc = include_str!("../python_links/controller/ReadoutLine/frequency_hz.md")]
    pub const fn frequency_hz(&self) -> Option<f64> {
        None
    }

    /// Rabi rate overrides are available on drive lines.
    #[doc = include_str!("../python_links/controller/ReadoutLine/amplitude_scale_rad_per_ns.md")]
    pub const fn amplitude_scale_rad_per_ns(&self) -> Option<f64> {
        None
    }

    /// Readout lines do not state individual analog envelope slew limits.
    #[doc = include_str!("../python_links/controller/ReadoutLine/max_slew_per_ns.md")]
    pub const fn max_slew_per_ns(&self) -> Option<f64> {
        None
    }

    /// Readout lines do not state individual analog frequency offset limits.
    #[doc = include_str!("../python_links/controller/ReadoutLine/max_frequency_offset_hz.md")]
    pub const fn max_frequency_offset_hz(&self) -> Option<f64> {
        None
    }

    /// Feedback source restrictions apply to drive lines.
    #[doc = include_str!("../python_links/controller/ReadoutLine/feedback_from.md")]
    pub const fn feedback_from(&self) -> Option<&[ReadoutSource]> {
        None
    }

    /// Only drive lines can opt into reaching carriers in transit.
    #[doc = include_str!("../python_links/controller/ReadoutLine/reaches_moving.md")]
    pub const fn reaches_moving(&self) -> bool {
        false
    }

    /// The round-trip delay in nanoseconds for every carrier the line reaches.
    pub fn return_delay_ns(&self) -> &BTreeMap<i64, f64> {
        &self.return_delay_ns
    }

    /// Write the equivalent system-file record, omitting default settings.
    pub fn as_dict(&self) -> Value {
        let mut record =
            serde_json::to_value(&self.options).expect("validated readout line options serialize");
        if let Some(delays) = return_delay_file_value(&self.return_delay_ns) {
            record["return_delay_ns"] = delays;
        }
        write_line(&self.qudits, record)
    }
}

const COMMON_FIELDS: &[&str] = &[
    "qudit",
    "qudits",
    "delay_ns",
    "max_concurrent_tones",
    "name",
    "transition",
    "max_instructions",
];
const DRIVE_FIELDS: &[&str] = &[
    "broadcast",
    "frequency_hz",
    "amplitude_scale_rad_per_ns",
    "max_slew_per_ns",
    "max_frequency_offset_hz",
    "reaches_moving",
    "feedback_from",
    "calibrations",
];
const READOUT_FIELDS: &[&str] = &[
    "return_delay_ns",
    "broadcast",
    "frequency_hz",
    "amplitude_scale_rad_per_ns",
    "max_slew_per_ns",
    "max_frequency_offset_hz",
    "reaches_moving",
    "feedback_from",
];

#[doc(hidden)]
pub fn readout_drive_field_default(field: &str, value: &Value, shared: bool) -> Option<bool> {
    Some(match field {
        "broadcast" => shared && value.as_bool() == Some(false),
        "frequency_hz" => shared && value.is_null(),
        "max_slew_per_ns" | "max_frequency_offset_hz" | "feedback_from" => value.is_null(),
        "reaches_moving" => value.as_bool() == Some(false),
        "amplitude_scale_rad_per_ns" => false,
        _ => return None,
    })
}

fn invalid(message: &str) -> LineError {
    LineError(message.into())
}

fn validate_line(qudits: &[i64], options: &LineOptions) -> Result<(), LineError> {
    if qudits.is_empty() || qudits.iter().any(|&qudit| qudit < 0) {
        return Err(invalid(
            "a line reaches at least one nonnegative carrier index",
        ));
    }
    let unique = qudits.iter().collect::<BTreeSet<_>>();
    if unique.len() != qudits.len() {
        return Err(invalid("a line lists a carrier twice"));
    }
    if !(1..=qudits.len()).contains(&options.max_concurrent_tones) {
        return Err(invalid(
            "max_concurrent_tones must be between 1 and the number of carriers",
        ));
    }
    if !options.delay_ns.is_finite() || options.delay_ns < 0.0 {
        return Err(invalid("delay_ns must be a finite time, 0 or more"));
    }
    if options.name.as_deref() == Some("") {
        return Err(invalid("line name must be nonempty"));
    }
    if options
        .transition
        .is_some_and(|[lower, upper]| lower >= upper)
    {
        return Err(invalid(
            "transition levels must be ordered from lower to upper",
        ));
    }
    if options.max_instructions == Some(0) {
        return Err(invalid("max_instructions must be an integer of at least 1"));
    }
    Ok(())
}

fn parse_line<T>(
    data: &Value,
    fields: &[&str],
    parse: impl FnOnce(Vec<i64>, &Value) -> Result<T, LineError>,
) -> Result<T, LineError> {
    if let Some(qudit) = data.as_i64() {
        return parse(vec![qudit], &json!({}));
    }
    let record = data
        .as_object()
        .ok_or_else(|| invalid("expected a line record or carrier index"))?;
    for field in record.keys() {
        if !COMMON_FIELDS.contains(&field.as_str()) && !fields.contains(&field.as_str()) {
            return Err(LineError(format!("unknown line field {field:?}")));
        }
    }
    let qudits = match (record.get("qudit"), record.get("qudits")) {
        (Some(qudit), None) => vec![i64::deserialize(qudit)?],
        (None, Some(qudits)) => Vec::<i64>::deserialize(qudits)?,
        _ => return Err(invalid("a line record must contain either qudit or qudits")),
    };
    parse(qudits, data)
}

fn write_line(qudits: &[i64], mut options: Value) -> Value {
    if let [qudit] = qudits {
        if options.as_object().is_some_and(serde_json::Map::is_empty) {
            return json!(qudit);
        }
        options["qudit"] = json!(qudit);
    } else {
        options["qudits"] = json!(qudits);
    }
    options
}

mod limit {
    use super::*;

    pub(super) fn serialize<S: Serializer>(
        value: &Option<f64>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            Some(value) if *value == f64::INFINITY => serializer.serialize_str("inf"),
            _ => value.serialize(serializer),
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<f64>, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::Null => Ok(None),
            Value::String(text) if text == "inf" => Ok(Some(f64::INFINITY)),
            value => value
                .as_f64()
                .map(Some)
                .ok_or_else(|| serde::de::Error::custom("expected a number or \"inf\"")),
        }
    }
}
