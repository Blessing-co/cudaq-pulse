// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    borrow::Cow,
    collections::BTreeMap,
    ffi::OsStr,
    fmt, fs, io,
    path::{Path, PathBuf},
    sync::LazyLock,
};

use serde::Deserialize;
use serde_json::{Map, Value, json};
use toml_edit::{ImDocument, Item, Table, Value as TomlValue};

use super::{ControllerSettings, DriveLine, PeerLatency, ReadoutLine, UpdateBus};
use crate::{
    formatting::{PythonString, closest},
    system::{
        CONTROLLER_FIELDS, ControllerConfiguration, Problem, ProblemKind,
        normalize_controller_record,
    },
};

const INSTALLED: &[&str] = &["reference.controller"];
const REFERENCE_FILE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../core/frontend/cudaq_pulse/controllers/reference/controller.toml"
);
const WIRING_FIELDS: &[&str] = &[
    "drive_lines",
    "readout_lines",
    "detectors",
    "peer_latency_cycles",
    "clock_skew_cycles",
    "alignment_tolerance_cycles",
    "update_buses",
];

/// Installed controller descriptions in name order.
pub fn installed_descriptions() -> &'static [&'static str] {
    INSTALLED
}

/// Installation-specific settings applied over a controller description.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct ControllerWiring {
    /// Replacement drive lines in declaration order.
    pub drive_lines: Option<Vec<DriveLine>>,
    /// Replacement readout lines in declaration order.
    pub readout_lines: Option<Vec<ReadoutLine>>,
    /// Detector indices keyed by physical carrier.
    pub detectors: Option<BTreeMap<i64, i64>>,
    /// Delay in controller cycles for outcomes forwarded to peer controllers.
    pub peer_latency_cycles: Option<PeerLatency>,
    /// Clock skew in controller cycles.
    pub clock_skew_cycles: Option<u64>,
    /// Allowed alignment error in controller cycles.
    pub alignment_tolerance_cycles: Option<f64>,
    /// Replacement shared update buses.
    pub update_buses: Option<Vec<UpdateBus>>,
}

impl ControllerWiring {
    fn into_overrides(self) -> Map<String, Value> {
        let mut fields = Map::new();
        if let Some(lines) = self.drive_lines {
            fields.insert(
                "drive_lines".into(),
                Value::Array(lines.iter().map(DriveLine::as_dict).collect()),
            );
        }
        if let Some(lines) = self.readout_lines {
            fields.insert(
                "readout_lines".into(),
                Value::Array(lines.iter().map(ReadoutLine::as_dict).collect()),
            );
        }
        if let Some(detectors) = self.detectors {
            fields.insert("detectors".into(), json!(detectors));
        }
        if let Some(latency) = self.peer_latency_cycles {
            let value = match latency {
                PeerLatency::Uniform(cycles) => json!(cycles),
                PeerLatency::ByController(cycles) => json!(cycles),
            };
            fields.insert("peer_latency_cycles".into(), value);
        }
        if let Some(skew) = self.clock_skew_cycles {
            fields.insert("clock_skew_cycles".into(), json!(skew));
        }
        if let Some(tolerance) = self.alignment_tolerance_cycles {
            fields.insert("alignment_tolerance_cycles".into(), json!(tolerance));
        }
        if let Some(buses) = self.update_buses {
            fields.insert(
                "update_buses".into(),
                Value::Array(buses.iter().map(UpdateBus::as_dict).collect()),
            );
        }
        fields
    }
}

/// One problem in an installed description, TOML file, or supplied override.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ControllerDescriptionProblem {
    /// Rejected field, its message, and a suggested correction when available.
    pub problem: Problem,
    /// One-based source line if the problem names an entry in a file.
    pub line: Option<usize>,
    /// One-based source column for TOML syntax errors.
    pub column: Option<usize>,
}

/// Failure to load or configure a controller description.
#[derive(Debug)]
#[non_exhaustive]
pub enum ControllerDescriptionError {
    /// The supplied name does not identify an installed description.
    UnknownName(String),
    /// The specified controller file could not be read.
    Read {
        /// File requested by the caller.
        file: PathBuf,
        /// Underlying filesystem or encoding error.
        source: io::Error,
    },
    /// The file or the supplied overrides are invalid.
    Definition {
        /// File that supplied an invalid description, when there is one.
        file: Option<PathBuf>,
        /// Whether parsing failed before the TOML could be validated.
        syntax: bool,
        /// Validation problems in source order.
        problems: Vec<ControllerDescriptionProblem>,
    },
}

impl ControllerDescriptionError {
    /// Input problems, with file coordinates where available.
    pub fn problems(&self) -> &[ControllerDescriptionProblem] {
        match self {
            Self::Definition { problems, .. } => problems,
            _ => &[],
        }
    }
}

impl fmt::Display for ControllerDescriptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownName(name) => {
                write!(f, "no controller description named {}", PythonString(name))?;
                if let Some(hint) = closest(name, INSTALLED) {
                    write!(f, " (did you mean {}?)", PythonString(hint))?;
                }
                write!(
                    f,
                    "; installed: {}, or give the path of a .toml file",
                    INSTALLED.join(", ")
                )
            }
            Self::Read { file, source } if source.kind() == io::ErrorKind::NotFound => write!(
                f,
                "no controller description file {}",
                PythonString(&file.to_string_lossy())
            ),
            Self::Read { file, source } => write!(f, "{}: {source}", file.display()),
            Self::Definition {
                file,
                syntax,
                problems,
            } => {
                if *syntax {
                    f.write_str("the controller description is not valid TOML:")?;
                } else {
                    let subject = if file.is_some() {
                        "the controller description"
                    } else {
                        "the controller overrides"
                    };
                    let count = problems.len();
                    let noun = if count == 1 { "problem" } else { "problems" };
                    write!(f, "{count} {noun} in {subject}:")?;
                }
                for item in problems {
                    f.write_str("\n  ")?;
                    if let Some(file) = file {
                        write!(f, "{}", file.display())?;
                        if let Some(line) = item.line {
                            write!(f, ":{line}")?;
                        }
                        if let Some(column) = item.column {
                            write!(f, ":{column}")?;
                        }
                        f.write_str(": ")?;
                    }
                    write!(f, "{}", item.problem)?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for ControllerDescriptionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// An owned controller definition ready to put into a quantum system.
#[derive(Clone, Debug)]
pub struct ControllerDescription {
    record: Value,
}

impl ControllerDescription {
    /// Read the current contents of an explicit TOML file.
    pub fn load(file: impl AsRef<Path>) -> Result<Self, ControllerDescriptionError> {
        let path = file.as_ref();
        let read_error = |source| ControllerDescriptionError::Read {
            file: path.into(),
            source,
        };
        let file = fs::canonicalize(path).map_err(read_error)?;
        let text = fs::read_to_string(&file).map_err(read_error)?;
        Self::parse(&file, &text)
    }

    /// Resolve a controller description compiled into the crate.
    pub fn from_name(name: &str) -> Result<Self, ControllerDescriptionError> {
        static REFERENCE: LazyLock<ControllerDescription> = LazyLock::new(|| {
            ControllerDescription::parse(
                Path::new(REFERENCE_FILE),
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../core/frontend/cudaq_pulse/controllers/reference/controller.toml"
                )),
            )
            .expect("the installed reference controller description is valid")
        });
        match name {
            "reference.controller" => Ok(REFERENCE.clone()),
            _ => Err(ControllerDescriptionError::UnknownName(name.into())),
        }
    }

    /// Apply typed installation wiring.
    pub fn with_wiring(
        &self,
        wiring: ControllerWiring,
    ) -> Result<Self, ControllerDescriptionError> {
        self.with_overrides(wiring.into_overrides())
    }

    /// Override any supported controller field using its system-file representation.
    pub fn with_overrides(
        &self,
        overrides: Map<String, Value>,
    ) -> Result<Self, ControllerDescriptionError> {
        if overrides.is_empty() {
            return Ok(self.clone());
        }
        let mut record = self
            .record
            .as_object()
            .expect("validated controller record")
            .clone();
        record.extend(overrides);
        let (record, problems) = validate_controller(record);
        if problems.is_empty() {
            Ok(Self { record })
        } else {
            Err(ControllerDescriptionError::Definition {
                file: None,
                syntax: false,
                problems: problems
                    .into_iter()
                    .map(|problem| located(problem, None, None))
                    .collect(),
            })
        }
    }

    /// Borrow the existing typed controller configuration.
    pub fn configuration(&self) -> ControllerConfiguration<'_> {
        ControllerConfiguration::from_record(&self.record)
    }

    /// Return this controller in quantum-system-file form.
    pub fn as_dict(&self) -> Value {
        let mut output = self.configuration().as_dict();
        if output["max_amplitude"].is_null() {
            output
                .as_object_mut()
                .expect("controller settings are a mapping")
                .remove("max_amplitude");
        }
        output
    }

    fn parse(file: &Path, text: &str) -> Result<Self, ControllerDescriptionError> {
        let text = if text.contains('\r') {
            Cow::Owned(text.replace("\r\n", "\n").replace('\r', "\n"))
        } else {
            Cow::Borrowed(text)
        };
        let document = ImDocument::parse(text.as_ref()).map_err(|error| {
            let coordinates = error.span().map(|span| coordinates(&text, span.start));
            ControllerDescriptionError::Definition {
                file: Some(file.into()),
                syntax: true,
                problems: vec![located(
                    issue("", error.message(), None, None),
                    coordinates.map(|(line, _)| line),
                    coordinates.map(|(_, column)| column),
                )],
            }
        })?;
        let mut given = Map::new();
        let mut problems = Vec::new();
        for (key, item) in document.iter() {
            if WIRING_FIELDS.contains(&key) {
                problems.push(issue(
                    key,
                    "is wiring, which the installation gives",
                    None,
                    Some(format!(
                        "set ControllerWiring.{key} when loading the controller"
                    )),
                ));
            } else if !CONTROLLER_FIELDS.contains(&key) {
                problems.push(unknown_field(key, &controller_description_fields()));
            } else if matches!(key, "max_slew_per_ns" | "max_frequency_offset_hz")
                && item.as_float() == Some(f64::INFINITY)
            {
                given.insert(key.into(), json!("inf"));
            } else if let Some(value) = item_value(item) {
                given.insert(key.into(), value);
            } else {
                problems.push(issue(
                    key,
                    "uses a TOML value this field cannot hold",
                    None,
                    None,
                ));
            }
        }
        for key in ["model", "version"] {
            if !given.get(key).is_some_and(Value::is_string) {
                problems.push(issue(
                    "",
                    format!("the description has no {key} (a string)"),
                    given.remove(key),
                    Some(format!("add {key} = \"...\"")),
                ));
            }
        }
        let (record, mut invalid) = validate_controller(given);
        problems.append(&mut invalid);
        if problems.is_empty() {
            return Ok(Self { record });
        }
        let mut problems: Vec<_> = problems
            .into_iter()
            .map(|problem| {
                let line = field_offset(&document, &problem.path)
                    .map(|offset| coordinates(&text, offset).0);
                located(problem, line, None)
            })
            .collect();
        problems.sort_by_key(|problem| problem.line.unwrap_or(usize::MAX));
        Err(ControllerDescriptionError::Definition {
            file: Some(file.into()),
            syntax: false,
            problems,
        })
    }
}

/// Load an installed name or a `.toml` file and apply its installation wiring.
#[doc = include_str!("../python_links/controller/load_controller.md")]
pub fn load_controller(
    description: impl AsRef<OsStr>,
    wiring: ControllerWiring,
) -> Result<ControllerDescription, ControllerDescriptionError> {
    let description = description.as_ref();
    let path = Path::new(description);
    let base = if path
        .extension()
        .is_some_and(|extension| extension == "toml")
    {
        ControllerDescription::load(path)?
    } else {
        ControllerDescription::from_name(&description.to_string_lossy())?
    };
    let overrides = wiring.into_overrides();
    if overrides.is_empty() {
        Ok(base)
    } else {
        base.with_overrides(overrides)
    }
}

fn controller_description_fields() -> Vec<&'static str> {
    CONTROLLER_FIELDS
        .iter()
        .copied()
        .filter(|key| !WIRING_FIELDS.contains(key))
        .collect()
}

fn issue(
    path: &str,
    message: impl Into<String>,
    value: Option<Value>,
    fix: Option<String>,
) -> Problem {
    Problem {
        path: path.into(),
        kind: ProblemKind::Invalid,
        message: message.into(),
        value,
        fix,
    }
}

fn unknown_field(field: &str, allowed: &[&str]) -> Problem {
    issue(
        field,
        "is not a controller field",
        None,
        closest(field, allowed).map(|hint| format!("did you mean {}?", PythonString(hint))),
    )
}

fn located(
    problem: Problem,
    line: Option<usize>,
    column: Option<usize>,
) -> ControllerDescriptionProblem {
    ControllerDescriptionProblem {
        problem,
        line,
        column,
    }
}

fn validate_controller(mut given: Map<String, Value>) -> (Value, Vec<Problem>) {
    let mut problems = Vec::new();
    given.retain(|field, _| {
        if CONTROLLER_FIELDS.contains(&field.as_str()) {
            true
        } else {
            problems.push(unknown_field(field, CONTROLLER_FIELDS));
            false
        }
    });
    // Some controller counts allow a whole floating-point value in a description.
    for name in [
        "instruction_cycles",
        "min_idle_cycles",
        "detector_recovery_cycles",
        "feedback_latency_cycles",
        "clock_skew_cycles",
        "max_condition_readouts",
    ] {
        if let Some(value) = given.get_mut(name)
            && let Some(count) = super::nonnegative_count(value)
            && let Ok(count) = i64::try_from(count)
        {
            *value = json!(count);
        }
    }
    let raw = Value::Object(given);
    let result = normalize_controller_record(&raw);
    let (record, mut rejected) = match result {
        Ok(normalized) => (normalized, Vec::new()),
        Err(problems) => (raw, problems),
    };
    check_scalar_settings(&record, &mut rejected);
    problems.append(&mut rejected);
    (record, problems)
}

fn check_scalar_settings(record: &Value, problems: &mut Vec<Problem>) {
    let mut check = |field: &str, valid: bool, message: String| {
        if !valid && !problems.iter().any(|problem| problem.path == field) {
            problems.push(issue(field, message, record.get(field).cloned(), None));
        }
    };
    let valid_minimum = record
        .get("min_pulse_cycles")
        .map_or(Some(0), Value::as_u64);
    if let Some(value) = record.get("min_pulse_cycles") {
        check(
            "min_pulse_cycles",
            valid_minimum.is_some(),
            format!("must be an int of at least 0, got {value}"),
        );
    }
    if let Some(value) = record
        .get("max_pulse_cycles")
        .filter(|value| !value.is_null())
    {
        let maximum = value.as_u64();
        let valid = maximum.is_some_and(|maximum| maximum >= valid_minimum.unwrap_or(0).max(1));
        let message = if let Some(minimum) = valid_minimum {
            format!(
                "must be None or an int of at least 1 and at least min_pulse_cycles ({minimum}), got {value}"
            )
        } else {
            format!("must be None or an int of at least 1, got {value}")
        };
        check("max_pulse_cycles", valid, message);
    }
    for field in ["max_instructions", "max_condition_readouts"] {
        if let Some(value) = record.get(field).filter(|value| !value.is_null()) {
            check(
                field,
                value.as_u64().is_some_and(|count| count > 0),
                format!("must be a positive int or None, got {value}"),
            );
        }
    }
    for field in ["sample_rate_ghz", "max_program_duration"] {
        if let Some(value) = record.get(field).filter(|value| !value.is_null()) {
            check(
                field,
                value
                    .as_f64()
                    .is_some_and(|value| value.is_finite() && value > 0.0),
                format!("must be a positive finite number or None, got {value}"),
            );
        }
    }
    for field in [
        "max_fine_delay_ns",
        "fine_delay_step_ns",
        "alignment_tolerance_cycles",
    ] {
        if let Some(value) = record.get(field) {
            check(
                field,
                value
                    .as_f64()
                    .is_some_and(|value| value.is_finite() && value >= 0.0),
                format!("must be a finite number >= 0, got {value}"),
            );
        }
    }
    let max_delay = record
        .get("max_fine_delay_ns")
        .map_or(Some(0.0), Value::as_f64);
    if let (Some(maximum), Some(step)) = (max_delay, record["fine_delay_step_ns"].as_f64())
        && maximum >= 0.0
        && step > maximum
    {
        check(
            "fine_delay_step_ns",
            false,
            format!("must be at most max_fine_delay_ns ({maximum})"),
        );
    }
    for (field, zero_allowed) in [
        ("max_slew_per_ns", false),
        ("max_frequency_offset_hz", true),
    ] {
        if let Some(value) = record.get(field).filter(|value| !value.is_null()) {
            check(
                field,
                value.as_str() == Some("inf")
                    || value.as_f64().is_some_and(|value| {
                        value.is_finite() && (value > 0.0 || (zero_allowed && value == 0.0))
                    }),
                format!("has an invalid analog limit {value}"),
            );
        }
    }
    for field in ["persistent_frames", "blocks_on_calls", "supports_timeouts"] {
        if let Some(value) = record.get(field) {
            check(
                field,
                value.is_boolean(),
                format!("must be a bool, got {value}"),
            );
        }
    }
    if problems.is_empty() && ControllerSettings::deserialize(record).is_err() {
        for (field, value) in record.as_object().expect("controller record") {
            if ControllerSettings::deserialize(json!({field: value})).is_err() {
                problems.push(issue(
                    field,
                    "has the wrong type",
                    Some(value.clone()),
                    None,
                ));
            }
        }
    }
}

fn field_offset(document: &ImDocument<&str>, path: &str) -> Option<usize> {
    let key = path.split(['[', '.']).next()?;
    let table = document.as_table();
    let item = table.get(key)?;
    if let Some(index) = path
        .strip_prefix(key)
        .and_then(|suffix| suffix.strip_prefix('['))
        .and_then(|suffix| suffix.split(']').next())
        .and_then(|index| index.parse::<usize>().ok())
    {
        let span = item
            .as_array()
            .and_then(|array| array.get(index))
            .and_then(TomlValue::span)
            .or_else(|| {
                item.as_array_of_tables()
                    .and_then(|array| array.get(index))
                    .and_then(Table::span)
            });
        if let Some(span) = span {
            return Some(span.start);
        }
    }
    table
        .key(key)
        .and_then(toml_edit::Key::span)
        .or_else(|| item.span())
        .map(|span| span.start)
}

fn coordinates(text: &str, offset: usize) -> (usize, usize) {
    let mut offset = offset.min(text.len());
    while !text.is_char_boundary(offset) {
        offset -= 1;
    }
    let before = &text[..offset];
    let line = before.bytes().filter(|&byte| byte == b'\n').count() + 1;
    let column = before
        .rsplit('\n')
        .next()
        .map_or(1, |tail| tail.chars().count() + 1);
    (line, column)
}

fn item_value(item: &Item) -> Option<Value> {
    match item {
        Item::None => None,
        Item::Value(value) => value_to_json(value),
        Item::Table(table) => table_value(table),
        Item::ArrayOfTables(tables) => tables
            .iter()
            .map(table_value)
            .collect::<Option<Vec<_>>>()
            .map(Value::Array),
    }
}

fn table_value(table: &Table) -> Option<Value> {
    table
        .iter()
        .map(|(name, item)| Some((name.to_owned(), item_value(item)?)))
        .collect::<Option<Map<_, _>>>()
        .map(Value::Object)
}

fn value_to_json(value: &TomlValue) -> Option<Value> {
    Some(match value {
        TomlValue::String(value) => json!(value.value()),
        TomlValue::Integer(value) => json!(value.value()),
        TomlValue::Float(value) if value.value().is_finite() => json!(value.value()),
        TomlValue::Float(_) | TomlValue::Datetime(_) => return None,
        TomlValue::Boolean(value) => json!(value.value()),
        TomlValue::Array(values) => {
            Value::Array(values.iter().map(value_to_json).collect::<Option<_>>()?)
        }
        TomlValue::InlineTable(table) => Value::Object(
            table
                .iter()
                .map(|(name, value)| Some((name.to_owned(), value_to_json(value)?)))
                .collect::<Option<_>>()?,
        ),
    })
}
