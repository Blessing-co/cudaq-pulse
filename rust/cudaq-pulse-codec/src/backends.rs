// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed readers for flat controller exports and backend diagnostics.

use std::{collections::BTreeMap, fmt};

use cudaq_pulse_electronics::formatting::{PythonString, closest};
use serde::Deserialize;
use serde_json::Value;

use crate::export::{Expression, Waveform, WaveformSamples};

mod diagnostics;

pub use diagnostics::BackendProblem;

/// The flat controller format read by this interface.
#[doc = include_str!("python_links/backends/FORMAT.md")]
pub const FORMAT: &str = "cudaq-pulse.controller/1";

/// The structured controller format with retained loops and physical lines.
pub const STRUCTURED_FORMAT: &str = "cudaq-pulse.controller/2";

/// Entry-point group used by Python packages that publish controller backends.
#[doc = include_str!("python_links/backends/GROUP.md")]
pub const GROUP: &str = "cudaq_pulse.backends";

/// The attempted name and the available alternatives at the time of lookup.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MissingBackend {
    /// Name requested by the application.
    pub name: String,
    /// Backend names available to this registry, in sorted order.
    pub available: Vec<String>,
}

impl fmt::Display for MissingBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<_> = self.available.iter().map(String::as_str).collect();
        let available = if names.is_empty() {
            "none".into()
        } else {
            names.join(", ")
        };
        write!(
            f,
            "no controller backend {} is installed (installed: {available})",
            PythonString(&self.name)
        )?;
        if let Some(candidate) = closest(&self.name, &names) {
            write!(f, "; did you mean {}?", PythonString(candidate))?;
        }
        write!(
            f,
            "; install a backend that registers an entry point in the '{}' group, or call backends.register(name, factory) in this process",
            GROUP
        )
    }
}

/// Why a backend could not read, emit, or run a program.
#[derive(Debug)]
#[non_exhaustive]
#[doc = include_str!("python_links/backends/BackendError.md")]
pub enum BackendError {
    /// A requested name has no registered factory.
    #[doc = include_str!("python_links/backends/BackendError/NotFound.md")]
    NotFound(MissingBackend),
    /// The backend cannot emit the program.
    #[doc = include_str!("python_links/backends/BackendError/Incompatible.md")]
    Incompatible(String),
    /// The program is not a well-formed flat export.
    InvalidProgram(serde_json::Error),
    /// The run failed after emission.
    Execution(String),
    /// A backend supplied structured details about a failure or refusal.
    #[non_exhaustive]
    WithProblems {
        /// The original error and its category.
        error: Box<Self>,
        /// The backend's problems in reporting order.
        problems: Vec<BackendProblem>,
    },
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(missing) => missing.fmt(f),
            Self::Incompatible(message) | Self::Execution(message) => f.write_str(message),
            Self::InvalidProgram(error) => write!(f, "invalid flat controller program: {error}"),
            Self::WithProblems { error, problems } => {
                const SHOWN: usize = 10;
                write!(f, "{error}:")?;
                for problem in problems.iter().take(SHOWN) {
                    write!(f, "\n  {problem}")?;
                }
                if problems.len() > SHOWN {
                    write!(f, "\n  ... and {} more", problems.len() - SHOWN)?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for BackendError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidProgram(error) => Some(error),
            Self::WithProblems { error, .. } => std::error::Error::source(error.as_ref()),
            _ => None,
        }
    }
}

/// One instruction read back from an emitted artifact.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct TimedInstruction {
    /// Instruction kind, such as `"drive"` or `"submit"`.
    pub kind: String,
    /// Pulse-line ID. For a submit or answer this is the link ID.
    pub line: i64,
    /// Instruction start in controller clock cycles.
    pub start_cycles: i64,
    /// Instruction duration in controller clock cycles.
    pub duration_cycles: i64,
}

/// Typed fields read by the backend interface from a flat controller export.
#[derive(Debug, Deserialize)]
pub struct FlatProgram {
    /// Export format identifier, checked against [`FORMAT`] when decoding.
    pub format: String,
    /// Controller clock frequency in GHz.
    pub clock_ghz: f64,
    /// Controller index, defaulting to zero when omitted.
    #[serde(default)]
    pub controller: i64,
    /// Controller limits used during compilation, when specified.
    pub limits: Option<FlatLimits>,
    /// Pulse lines referenced by the program.
    pub lines: Vec<FlatLine>,
    /// Classical links keyed by link ID.
    #[serde(default)]
    pub links: BTreeMap<i64, FlatLink>,
    /// Scheduled events in program order.
    pub events: Vec<FlatEvent>,
}

impl FlatProgram {
    /// Decode native flat export bytes. An unsupported format is refused
    /// before decoding its events.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BackendError> {
        let document = serde_json::from_slice(bytes).map_err(BackendError::InvalidProgram)?;
        Self::from_value(document)
    }

    /// Decode a flat export already read as JSON.
    pub fn from_value(document: Value) -> Result<Self, BackendError> {
        let format = document["format"].as_str().unwrap_or("<missing format>");
        Self::check_format(format)?;
        serde_json::from_value(document).map_err(BackendError::InvalidProgram)
    }

    /// Accept [`FORMAT`] or return an incompatible-format error.
    pub fn check_format(format: &str) -> Result<(), BackendError> {
        if format != FORMAT {
            return Err(BackendError::Incompatible(format!("cannot read {format}")));
        }
        Ok(())
    }
}

/// Controller limits used when interpreting a flat program.
#[derive(Debug, Deserialize)]
pub struct FlatLimits {
    /// Number of clock cycles per controller scheduling timestep.
    pub cycles_per_timestep: i64,
    /// Controller waveform sample rate in GHz, when specified.
    pub sample_rate_ghz: Option<f64>,
    /// Local feedback delay in clock cycles, defaulting to zero.
    #[serde(default)]
    pub feedback_latency_cycles: i64,
    /// Delay for forwarding an outcome to peer controllers, when specified.
    pub peer_latency_cycles: Option<PeerLatency>,
    /// Minimum spacing between pulse starts on a line.
    pub instruction_cycles: Option<i64>,
    /// Limit on the number of pulses resident on the controller.
    pub max_pulses: Option<usize>,
    /// Supported event kinds, when the controller enumerates them.
    pub supports: Option<Vec<String>>,
}

/// Forwarding delay in the sending controller's own clock cycles.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum PeerLatency {
    /// The same delay applies to every receiving controller.
    All(i64),
    /// Delays keyed by the receiving controller's index.
    Receivers(BTreeMap<i64, i64>),
}

/// Pulse line identified by index and role in the export.
#[derive(Debug, Deserialize)]
pub struct FlatLine {
    /// Line ID referenced by pulse events.
    pub line: i64,
    /// Line role, such as `"drive"` or `"readout"`.
    pub role: String,
    /// Qudit index in the flat line record.
    pub qudit: i64,
    /// Qudit indices reached by a shared line.
    pub qudits: Option<Vec<i64>>,
}

/// Typed information about one classical link.
#[derive(Debug, Deserialize)]
pub struct FlatLink {
    /// Link name when the control system assigns one.
    pub name: Option<String>,
}

/// Scheduled instruction with the fields applicable to its event kind.
#[derive(Debug, Deserialize)]
pub struct FlatEvent {
    /// Position in the flat export's event array.
    pub index: i64,
    /// Event kind, such as `"drive"`, `"wait"`, or `"answer"`.
    pub kind: String,
    /// Pulse-line ID, or the link ID for a classical call.
    pub line: Option<i64>,
    /// Oscillator slot when the event addresses a tone on a shared line.
    pub tone_slot: Option<i64>,
    /// Scheduled start in controller clock cycles, when available.
    pub start_cycles: Option<i64>,
    /// Scheduled duration in clock cycles, or the lower bound for a variable wait.
    pub duration_cycles: Option<i64>,
    /// Tone frequency in hertz at the event, when known at compile time.
    pub frequency_hz: Option<f64>,
    /// Tone phase in radians at the event, when known at compile time.
    pub phase_rad: Option<f64>,
    /// Identifier of a tone whose state depends on runtime values.
    pub tone: Option<i64>,
    /// Overall complex gain of a drive or readout envelope.
    pub amplitude: Option<FlatGain>,
    /// Waveform expression for a drive or readout envelope.
    pub waveform: Option<Waveform>,
    /// Link ID of a classical submit or answer.
    pub link: Option<i64>,
    /// Answer wait mode, such as `"bounded"`, `"blocking"`, or `"timeout"`.
    pub wait: Option<String>,
    /// Upper bound on a variable wait in clock cycles.
    pub max_cycles: Option<i64>,
    /// Expression for the runtime length of a variable wait in clock cycles.
    pub length: Option<Expression>,
    /// Classical function name for a submit or answer event.
    pub function: Option<String>,
    /// Readout event indices whose outcomes a submit passes to the function.
    #[serde(default)]
    pub measurements: Vec<i64>,
    /// Submit argument expressions in function argument order.
    #[serde(default)]
    pub operands: Vec<Expression>,
    /// Branch arm requirements for this event, outermost first.
    pub conditions: Vec<FlatCondition>,
}

/// Branch requirement guarding an event in the schedule.
#[derive(Debug, Deserialize)]
pub struct FlatCondition {
    /// Branch identifier shared by the two arms.
    pub branch: i64,
    /// Required predicate value. The `if` arm requires `true`.
    pub arm: bool,
    /// Predicate kind, such as `"is_set"`, `"answer"`, or `"expression"`.
    pub test: String,
    /// Answer event indices referenced by the predicate.
    #[serde(default)]
    pub answers: Vec<i64>,
    /// Readout event indices referenced by the predicate.
    #[serde(default)]
    pub readouts: Vec<i64>,
    /// Result index selected when testing an answer value.
    pub result: Option<i64>,
}

/// Complex gain applied to a pulse envelope.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct FlatGain {
    /// Real component of the gain.
    pub re: f64,
    /// Imaginary component of the gain.
    pub im: f64,
}

impl FlatGain {
    /// Euclidean magnitude of the complex gain.
    pub fn magnitude(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Divide sampled I/Q by this complex gain. Zero-gain pulses retain
    /// their zero samples and need their own waveform table entry.
    pub fn normalize(self, samples: &mut WaveformSamples) {
        let scale = self.re.abs().max(self.im.abs());
        if scale == 0.0 {
            return;
        }
        let re = self.re / scale;
        let im = self.im / scale;
        let square = re * re + im * im;
        for (x, y) in samples.re.iter_mut().zip(&mut samples.im) {
            let normalized_re = ((*x * re + *y * im) / square) / scale;
            *y = ((*y * re - *x * im) / square) / scale;
            *x = normalized_re;
        }
    }
}
