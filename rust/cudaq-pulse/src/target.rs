// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{self, Write},
    fs, io,
    path::Path,
    sync::Arc,
};

use serde::Deserialize;
use serde_json::{Number, Value};

use crate::ErrorKind;
use crate::compiler::ScheduledLineComponent;
use crate::controller::{CouplingLine, CouplingLineOptions};
use crate::formatting::write_python_float;
use crate::gates::{Gate, GateCalibration};
use crate::module::ControlAttributes;
use crate::simulation::SystemReadoutCrosstalk;

mod drive_line_calibration;
mod motion;
mod named_line_diagnostics;
mod pump;

pub use motion::MoveLineConfiguration;

const FORMAT: &str = "cudaq-pulse.target/1";
const GATE_COUNT: usize = Gate::Z as usize + 1;

/// Failure to read or validate a compile target.
#[derive(Debug)]
#[non_exhaustive]
pub enum TargetError {
    /// The target file could not be read.
    Io(io::Error),
    /// The JSON syntax or field types are invalid.
    Json(serde_json::Error),
    /// The reader does not support this target format.
    UnsupportedFormat(String),
    /// The target fields disagree or contain invalid values.
    Invalid(String),
}

impl TargetError {
    /// Return the category of a target read or validation failure.
    pub const fn kind(&self) -> ErrorKind {
        match self {
            Self::Io(_) => ErrorKind::Io,
            Self::Json(_) | Self::Invalid(_) => ErrorKind::InvalidValue,
            Self::UnsupportedFormat(_) => ErrorKind::Unsupported,
        }
    }
}

impl fmt::Display for TargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read compile target: {error}"),
            Self::Json(error) => write!(f, "invalid compile target JSON: {error}"),
            Self::UnsupportedFormat(format) => {
                write!(f, "unsupported compile target format {format}")
            }
            Self::Invalid(message) => write!(f, "invalid compile target: {message}"),
        }
    }
}

impl std::error::Error for TargetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Json(error) => Some(error),
            _ => None,
        }
    }
}

fn invalid(message: impl Into<String>) -> TargetError {
    TargetError::Invalid(message.into())
}

/// A drive or readout line in a compile target.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "snake_case")]
pub enum LineRole {
    /// Line used to drive a carrier transition.
    Drive,
    /// Line used to measure a carrier.
    Readout,
}

/// The cycle grid and sample rate of a line.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub struct LineGrid {
    /// Number of program-clock cycles between placements on this line.
    pub grid_cycles: u64,
    /// Samples per program-clock cycle as a numerator and denominator.
    pub sample_rate: [u64; 2],
}

/// The default and explicitly available tones of a line.
#[derive(Clone, Debug, PartialEq)]
pub struct LineTones {
    /// Levels of the default transition, lower level first.
    pub default_transition: [i64; 2],
    /// Resolved frequency in Hz for each transition.
    pub frequencies_hz: BTreeMap<[i64; 2], f64>,
}

/// Default scheduling scalars from a compile target.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub struct ScheduleSettings {
    /// Number of concurrent drive lanes available for scheduling.
    pub drive_lanes: i64,
    /// Number of concurrent readout lanes available for scheduling.
    pub readout_lanes: i64,
    /// Readout latency in program clock cycles.
    pub readout_latency_cycles: i64,
    /// Cost to switch lines, in program clock cycles.
    pub line_switch_penalty_cycles: i64,
}

#[derive(Deserialize)]
struct Frequency {
    qudit: i64,
    frequency_hz: f64,
}

#[derive(Deserialize)]
struct Tone {
    transition: [i64; 2],
    frequency_hz: Option<f64>,
}

#[derive(Deserialize)]
struct ToneRow {
    qudit: i64,
    is_readout: bool,
    default_transition: [i64; 2],
    tones: Vec<Tone>,
}

#[derive(Deserialize)]
struct DerivedTone {
    qudit: i64,
    is_readout: bool,
    transition: [i64; 2],
    frequency_hz: f64,
}

#[derive(Deserialize)]
struct DerivedNumeric {
    qudit_frequencies_hz: Vec<Frequency>,
    readout_frequencies_hz: Vec<Frequency>,
    line_tones: Vec<DerivedTone>,
}

#[derive(Deserialize)]
struct GridRow {
    qudit: i64,
    role: LineRole,
    #[serde(flatten)]
    grid: LineGrid,
}

#[derive(Deserialize)]
struct GateCalibrationRow {
    qudit: i64,
    gate: Gate,
    transition: [i64; 2],
    pulse: GateCalibration,
}

#[derive(Deserialize)]
struct NamedDriveData {
    transition: Option<[i64; 2]>,
    amplitude_scale_rad_per_ns: Option<f64>,
}

#[derive(Clone, Copy)]
pub(crate) struct LineSpecification {
    pub(crate) number: i64,
    pub(crate) frequency_hz: Option<f64>,
    pub(crate) amplitude_scale_rad_per_ns: Option<f64>,
    pub(crate) transition: Option<[i64; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LinearDrive {
    pub(crate) scale: f64,
    pub(crate) anharmonicity_rad_per_ns: Option<f64>,
    pub(crate) ladder: bool,
}

#[derive(Deserialize)]
struct WireControlSystem {
    #[serde(default)]
    native: ControlAttributes,
}

#[derive(Deserialize)]
struct WireTarget {
    carrier_count: usize,
    carrier_ids: Vec<i64>,
    clock_ghz: f64,
    clock_ratio: [Number; 2],
    layout: Vec<i64>,
    own_carrier: bool,
    qudit_frequencies_hz: Vec<Option<f64>>,
    readout_frequencies_hz: Vec<Option<f64>>,
    #[serde(default)]
    readout_depletion_ns: Vec<f64>,
    line_tones: Vec<ToneRow>,
    line_grids: Vec<GridRow>,
    control_system: WireControlSystem,
    calibration_definitions: BTreeMap<String, String>,
    #[serde(default)]
    gate_calibrations: Vec<GateCalibrationRow>,
    derived_numeric: DerivedNumeric,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SimulationCarrierDefaults {
    pub(crate) levels: usize,
    pub(crate) thermal_population: f64,
    pub(crate) t1_ns: Option<f64>,
    pub(crate) t2_ns: Option<f64>,
    pub(crate) t2_echo_ns: Option<f64>,
    pub(crate) bare_frequency_hz: f64,
    pub(crate) anharmonicity_hz: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct SimulationTransitionDecay {
    pub(crate) t1: Value,
    pub(crate) ramsey: Value,
    pub(crate) echo: Value,
}

#[derive(Clone, Debug)]
pub(crate) struct SimulationInteractions {
    pub(crate) exchange: Vec<crate::system::Coupling>,
    pub(crate) operators: Vec<crate::system::CustomCouplingOperator>,
    pub(crate) control_callbacks: Vec<crate::system::PairControlCallback>,
    pub(crate) residual_zz: Vec<crate::system::ResidualZZ>,
    pub(crate) cat: Option<crate::system::CatSimulation>,
    pub(crate) dressed_frames: bool,
    pub(crate) reference: SimulationFrequencyReference,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SimulationFrequencyReference {
    Absolute,
    SharedReference,
    OwnCarrier,
}

/// Compilation data exported by a quantum system.
///
/// A target retains its versioned data and resolves derived frequencies for
/// the native compiler. Frequency slices are indexed by physical carrier ID.
#[derive(Clone, Debug)]
pub struct Target {
    data: Arc<TargetData>,
    calibration_definitions: Arc<BTreeMap<String, String>>,
    bare_unit_reference_hz: Option<f64>,
    pub(crate) acquisition_timing: crate::controller::acquisition::AcquisitionTiming,
    pub(crate) shot_hardware: Option<Arc<crate::compiler::ShotHardware>>,
    system_readout_crosstalk: Option<Arc<SystemReadoutCrosstalk>>,
    // The physical drive model is supplied by the system, outside the target document.
    linear_drives: Option<Arc<BTreeMap<i64, LinearDrive>>>,
    rabi_responses: crate::system::RabiResponses,
    pub(crate) motion: Option<Arc<motion::MotionSettings>>,
}

#[derive(Clone, Debug)]
struct TargetData {
    document: Value,
    system_name: String,
    carrier_count: usize,
    carrier_ids: Vec<i64>,
    clock_ghz: f64,
    clock_ratio: [Number; 2],
    layout: Vec<i64>,
    own_carrier: bool,
    qudit_frequencies_hz: Vec<f64>,
    readout_frequencies_hz: Vec<f64>,
    readout_depletion_ns: Vec<f64>,
    tones: BTreeMap<(i64, bool), LineTones>,
    grids: BTreeMap<(i64, LineRole), LineGrid>,
    schedule: ScheduleSettings,
    native_control: ControlAttributes,
    has_readout_choices: bool,
    has_drive_line_calibrations: bool,
    has_instruction_limits: bool,
    first_transition_gates: Vec<[Option<GateCalibration>; GATE_COUNT]>,
    gate_calibrations: BTreeMap<(i64, Gate, [i64; 2]), GateCalibration>,
    line_components: Option<Arc<BTreeMap<Vec<i64>, ScheduledLineComponent>>>,
}

impl Target {
    pub(crate) fn set_system_name(&mut self, name: &str) {
        if self.data.system_name != name {
            Arc::make_mut(&mut self.data).system_name = name.to_owned();
        }
    }

    pub(crate) fn system_name(&self) -> &str {
        &self.data.system_name
    }

    pub(crate) fn set_system_format(&mut self, format: &str) {
        if self.data.document["system_format"].as_str() != Some(format) {
            Arc::make_mut(&mut self.data).document["system_format"] = Value::from(format);
        }
    }

    pub(crate) fn has_only_new_line_delays(&self, other: &Self) -> bool {
        if self
            .native_control()
            .same_line_delays(other.native_control())
            || self.calibration_definitions != other.calibration_definitions
            || self.linear_drives != other.linear_drives
            || !self.rabi_responses.same_as(&other.rabi_responses)
            || !self.has_same_coupling_operators(other)
        {
            return false;
        }
        let same_motion = match (&self.motion, &other.motion) {
            (None, None) => true,
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            _ => false,
        };
        let relaxes = |target: &Self| {
            target
                .shot_hardware
                .as_ref()
                .is_some_and(|shot| shot.has_relaxation())
        };
        same_motion
            && relaxes(self) == relaxes(other)
            && without_line_delays(&self.data.document) == without_line_delays(&other.data.document)
    }

    pub(crate) fn cpu_only_model(&self) -> Option<&'static str> {
        (self.data.document["simulation_model"].as_str() == Some("neutral_atom"))
            .then_some("NeutralAtomModel")
    }

    pub(crate) fn export_control_system(&self) -> &Value {
        &self.data.document["control_system"]
    }

    pub(crate) fn has_instruction_limits(&self) -> bool {
        self.data.has_instruction_limits
    }

    pub(crate) fn export_coupling_lines(&self) -> &[Value] {
        self.data.document["coupling_lines"]
            .as_array()
            .expect("validated target coupling lines")
    }

    pub(crate) fn export_coupling_pair(&self, pair: [i64; 2]) -> Option<&Value> {
        self.export_coupling_lines().iter().find(|line| {
            line["qudits"].as_array().is_some_and(|members| {
                members.len() == 2 && members.iter().map(Value::as_i64).eq(pair.map(Some))
            })
        })
    }

    pub(crate) fn processor_dispatch_key(&self, link: u32, function: &str) -> Option<u32> {
        let row = self.export_control_system()["links"]
            .as_array()?
            .iter()
            .find(|row| row["id"].as_u64() == Some(u64::from(link)))?;
        u32::try_from(row["dispatch_keys"][function]["key"].as_u64()?).ok()
    }

    pub(crate) fn line_availability(&self, carriers: &[i64]) -> Vec<(bool, bool)> {
        let owners = self.export_control_system()["line_owners"]
            .as_array()
            .expect("validated line owners");
        if owners.is_empty() {
            return Vec::new();
        }
        carriers
            .iter()
            .map(|&carrier| {
                let has_line = |role| {
                    owners.iter().any(|row| {
                        row["qudit"].as_i64() == Some(carrier) && row["role"].as_str() == Some(role)
                    })
                };
                (has_line("drive"), has_line("readout"))
            })
            .collect()
    }

    fn controller_lines_on(&self, qudit: i64, field: &'static str) -> impl Iterator<Item = &Value> {
        controller_lines(self.export_control_system(), field)
            .filter(move |line| line_carriers(line).any(|carrier| carrier == qudit))
    }

    fn drive_lines_on(&self, qudit: i64) -> impl Iterator<Item = &Value> {
        self.controller_lines_on(qudit, "drive_lines")
    }

    pub(crate) fn set_linear_drives(&mut self, drives: BTreeMap<i64, LinearDrive>) {
        self.linear_drives = (!drives.is_empty()).then(|| Arc::new(drives));
    }

    pub(crate) fn set_line_components(
        &mut self,
        components: BTreeMap<Vec<i64>, ScheduledLineComponent>,
    ) {
        if self.data.line_components.is_some() || !components.is_empty() {
            Arc::make_mut(&mut self.data).line_components =
                (!components.is_empty()).then(|| Arc::new(components));
        }
    }

    pub(crate) fn line_component(&self, qudits: &[i64]) -> Option<&ScheduledLineComponent> {
        self.data.line_components.as_ref()?.get(qudits)
    }

    pub(crate) fn linear_drive(&self, carrier: i64) -> Option<LinearDrive> {
        self.linear_drives.as_ref()?.get(&carrier).copied()
    }

    pub(crate) fn rabi_response(&self, carrier: i64) -> Option<&crate::system::RabiResponse> {
        self.rabi_responses.get(carrier)
    }

    pub(crate) fn default_linear_drive(&self, carrier: i64) -> Option<LinearDrive> {
        let drive = self.linear_drive(carrier)?;
        let tones = self.line_tones(carrier, LineRole::Drive)?;
        let broadcast = self
            .drive_controller(carrier)
            .and_then(|controller| controller["limits"]["drive_lines"].as_array())
            .and_then(|lines| {
                lines
                    .iter()
                    .find(|line| line_carriers(line).any(|qudit| qudit == carrier))
            })
            .is_some_and(|line| line["broadcast"] == true);
        (tones.default_transition == [0, 1] && !broadcast).then_some(drive)
    }

    fn drive_controller(&self, carrier: i64) -> Option<&Value> {
        let control = self.export_control_system();
        let controllers = control["controllers"].as_array()?;
        if let [controller] = controllers.as_slice() {
            return Some(controller);
        }
        let owner = control["line_owners"]
            .as_array()?
            .iter()
            .find(|row| row["role"] == "drive" && row["qudit"].as_i64() == Some(carrier))?;
        controllers.get(usize::try_from(owner["controller"].as_u64()?).ok()?)
    }

    pub(crate) fn drive_amplitude_limit(&self, carrier: i64) -> Option<f64> {
        self.drive_controller(carrier)?["limits"]["max_amplitude"].as_f64()
    }

    fn resolve_named_drive_line(
        &self,
        qudit: i64,
        number: usize,
        line: &Value,
    ) -> Option<LineSpecification> {
        line["name"].as_str()?;
        if line["broadcast"] == true {
            return None;
        }
        let data = NamedDriveData::deserialize(line).ok()?;
        let number = i64::try_from(number).ok()?;
        let mut frequency_hz = None;
        if let Some([lower, upper]) = data.transition {
            if !(0..=0x3fff).contains(&lower) || !(lower + 1..=0xffff).contains(&upper) {
                return None;
            }
            let tones = self.line_tones(qudit, LineRole::Drive)?;
            let transition = [lower, upper];
            if transition != tones.default_transition {
                frequency_hz = Some(*tones.frequencies_hz.get(&transition)?);
            }
        }
        if data
            .amplitude_scale_rad_per_ns
            .is_some_and(|scale| !scale.is_finite() || scale <= 0.0)
        {
            return None;
        }
        Some(LineSpecification {
            number,
            frequency_hz,
            amplitude_scale_rad_per_ns: data.amplitude_scale_rad_per_ns,
            transition: data.transition,
        })
    }

    pub(crate) fn named_drive_line(&self, qudit: i64, name: &str) -> Option<LineSpecification> {
        let (number, line) = self
            .drive_lines_on(qudit)
            .enumerate()
            .find(|(_, line)| line["name"].as_str() == Some(name))?;
        self.resolve_named_drive_line(qudit, number, line)
    }

    pub(crate) fn named_drive_members(
        &self,
        name: &str,
    ) -> Result<Vec<(i64, LineSpecification)>, &'static str> {
        let line = controller_lines(self.export_control_system(), "drive_lines")
            .find(|line| line["name"].as_str() == Some(name))
            .ok_or("the target does not publish this named drive line")?;
        let mut members = line_carriers(line).peekable();
        if members.peek().is_none() {
            return Err("the named drive line does not reach a carrier");
        }
        members
            .map(|carrier| {
                if self.data.carrier_ids.binary_search(&carrier).is_err() {
                    return Err("the named drive line reaches a carrier outside the target");
                }
                self.named_drive_line(carrier, name)
                    .map(|placement| (carrier, placement))
                    .ok_or("the named drive line has invalid placement settings")
            })
            .collect()
    }

    pub(crate) fn readout_line_specification(
        &self,
        qudit: i64,
        name: Option<&str>,
    ) -> Result<Option<LineSpecification>, &'static str> {
        if !self.data.has_readout_choices {
            return Ok(None);
        }
        let mut lines = self
            .controller_lines_on(qudit, "readout_lines")
            .enumerate()
            .peekable();
        let selected =
            if let Some(name) = name {
                lines.find(|(_, line)| line["name"].as_str() == Some(name))
            } else {
                let Some(first) = lines.next() else {
                    return Ok(None);
                };
                if first.1["name"].is_null() || lines.peek().is_none() {
                    Some(first)
                } else {
                    Some(lines.find(|(_, line)| line["name"].is_null()).ok_or(
                        "several named readout lines reach this carrier; choose one by name",
                    )?)
                }
            };
        selected
            .map(|(number, line)| self.resolve_readout_line(qudit, number, line))
            .transpose()
    }

    pub(crate) fn readout_line_members(
        &self,
        name: &str,
    ) -> Result<Vec<(i64, LineSpecification)>, &'static str> {
        let groups: Vec<_> =
            controller_lines(self.export_control_system(), "readout_lines").collect();
        let (index, group) = groups
            .iter()
            .enumerate()
            .find(|(_, line)| line["name"].as_str() == Some(name))
            .ok_or("the target does not publish this named readout line")?;
        let mut carriers = line_carriers(group).peekable();
        if carriers.peek().is_none() {
            return Err("the named readout line does not reach a carrier");
        }
        carriers
            .map(|qudit| {
                if self.data.carrier_ids.binary_search(&qudit).is_err() {
                    return Err("the named readout line reaches a carrier outside the target");
                }
                let preceding = groups[..index]
                    .iter()
                    .filter(|line| line_carriers(line).any(|carrier| carrier == qudit))
                    .count();
                self.resolve_readout_line(qudit, preceding, group)
                    .map(|specification| (qudit, specification))
            })
            .collect()
    }

    fn resolve_readout_line(
        &self,
        qudit: i64,
        number: usize,
        line: &Value,
    ) -> Result<LineSpecification, &'static str> {
        let number = i64::try_from(number).map_err(|_| "readout line index is too large")?;
        let transition = line
            .get("transition")
            .filter(|value| !value.is_null())
            .map(<[i64; 2]>::deserialize)
            .transpose()
            .map_err(|_| "a readout line transition needs two levels")?;
        if let Some([lower, upper]) = transition {
            let valid = (0..=0x3fff).contains(&lower)
                && (lower + 1..=0xffff).contains(&upper)
                && self
                    .line_tones(qudit, LineRole::Drive)
                    .is_some_and(|tones| tones.frequencies_hz.contains_key(&[lower, upper]));
            if !valid {
                return Err(
                    "the readout line distinguishes a transition this carrier does not have",
                );
            }
        }
        Ok(LineSpecification {
            number,
            frequency_hz: None,
            amplitude_scale_rad_per_ns: None,
            transition,
        })
    }

    pub(crate) fn named_drive_specification(
        &self,
        qudit: i64,
        number: usize,
    ) -> Option<LineSpecification> {
        let line = self.drive_lines_on(qudit).nth(number)?;
        self.resolve_named_drive_line(qudit, number, line)
    }

    pub(crate) fn named_drive_frequency(&self, qudit: i64, number: usize) -> Option<f64> {
        self.named_drive_specification(qudit, number)?.frequency_hz
    }

    pub(crate) fn broadcast_drive_calibration(
        &self,
        anchor: i64,
        number: usize,
    ) -> Option<Option<f64>> {
        let line = self.drive_lines_on(anchor).nth(number)?;
        if line["broadcast"] != true {
            return None;
        }
        let data = NamedDriveData::deserialize(line).ok()?;
        // The shared line is placed with its default transition.
        if data
            .transition
            .is_some_and(|transition| transition != [0, 1])
            || data
                .amplitude_scale_rad_per_ns
                .is_some_and(|scale| !scale.is_finite() || scale <= 0.0)
        {
            return None;
        }
        Some(data.amplitude_scale_rad_per_ns)
    }

    pub(crate) fn broadcast_drive_line(&self, members: &[i64]) -> Option<(LineSpecification, f64)> {
        let first = *members.first()?;
        let mut lines = self.drive_lines_on(first).enumerate().filter(|(_, line)| {
            line["broadcast"] == true
                && line["qudits"].as_array().is_some_and(|qudits| {
                    qudits
                        .iter()
                        .map(Value::as_i64)
                        .eq(members.iter().copied().map(Some))
                })
        });
        let (number, line) = lines.next()?;
        if lines.next().is_some() {
            return None;
        }
        self.resolve_broadcast_drive_line(members, number, line)
    }

    pub(crate) fn named_broadcast_drive_line(
        &self,
        name: &str,
    ) -> Option<(Vec<i64>, LineSpecification, f64)> {
        let lines: Vec<_> = controller_lines(self.export_control_system(), "drive_lines").collect();
        let (index, line) = lines
            .iter()
            .enumerate()
            .find(|(_, line)| line["broadcast"] == true && line["name"].as_str() == Some(name))?;
        let members = self.broadcast_members(line)?;
        let number = lines[..index]
            .iter()
            .filter(|line| line_carriers(line).any(|qudit| qudit == members[0]))
            .count();
        let (placement, frequency_hz) =
            self.resolve_broadcast_drive_line(&members, number, line)?;
        Some((members, placement, frequency_hz))
    }

    fn broadcast_members(&self, line: &Value) -> Option<Vec<i64>> {
        let mut members = Vec::<i64>::deserialize(&line["qudits"]).ok()?;
        members.sort_unstable();
        (members.len() >= 2
            && !members.windows(2).any(|pair| pair[0] == pair[1])
            && members
                .iter()
                .all(|member| self.data.carrier_ids.binary_search(member).is_ok()))
        .then_some(members)
    }

    fn resolve_broadcast_drive_line(
        &self,
        members: &[i64],
        number: usize,
        line: &Value,
    ) -> Option<(LineSpecification, f64)> {
        let [first, rest @ ..] = members else {
            return None;
        };
        let data = NamedDriveData::deserialize(line).ok()?;
        let placement = LineSpecification {
            number: i64::try_from(number).ok()?,
            frequency_hz: None,
            amplitude_scale_rad_per_ns: data.amplitude_scale_rad_per_ns,
            transition: data.transition,
        };
        if data.transition.is_some_and(|[lower, upper]| {
            !(0..=0x3fff).contains(&lower)
                || !(lower + 1..=0xffff).contains(&upper)
                || members.iter().any(|&carrier| {
                    self.line_tones(carrier, LineRole::Drive)
                        .is_none_or(|tones| !tones.frequencies_hz.contains_key(&[lower, upper]))
                })
        }) || data
            .amplitude_scale_rad_per_ns
            .is_some_and(|scale| !scale.is_finite() || scale <= 0.0)
        {
            return None;
        }
        if self.data.own_carrier {
            return line["frequency_hz"].is_null().then_some((placement, 0.0));
        }
        if let Some(frequency) = line["frequency_hz"].as_f64() {
            return (frequency.is_finite() && frequency > 0.0).then_some((placement, frequency));
        }
        let frequency_at = |carrier: i64| {
            if let Some(transition) = data.transition {
                self.line_tones(carrier, LineRole::Drive)?
                    .frequencies_hz
                    .get(&transition)
                    .copied()
            } else {
                self.data
                    .qudit_frequencies_hz
                    .get(usize::try_from(carrier).ok()?)
                    .copied()
            }
        };
        let frequency = frequency_at(*first)?;
        rest.iter()
            .all(|&carrier| frequency_at(carrier) == Some(frequency))
            .then_some((placement, frequency))
    }

    pub(crate) fn configured_drive_transition(
        &self,
        carrier: i64,
        number: i64,
    ) -> Option<[i64; 2]> {
        let line = self
            .drive_lines_on(carrier)
            .nth(usize::try_from(number).ok()?)?;
        <[i64; 2]>::deserialize(&line["transition"]).ok()
    }

    pub(crate) fn single_controller_detectors(&self) -> Option<BTreeMap<i64, i64>> {
        let [controller] = self.export_control_system()["controllers"]
            .as_array()?
            .as_slice()
        else {
            return None;
        };
        Self::detectors_of(controller)
    }

    pub(crate) fn controller_detectors(&self, index: usize) -> Option<BTreeMap<i64, i64>> {
        let controller = self.export_control_system()["controllers"]
            .as_array()?
            .get(index)?;
        Self::detectors_of(controller)
    }

    fn detectors_of(controller: &Value) -> Option<BTreeMap<i64, i64>> {
        let assignments = controller["limits"]["detectors"].as_object()?;
        let detectors: BTreeMap<_, _> = assignments
            .iter()
            .filter_map(|(qudit, detector)| Some((qudit.parse().ok()?, detector.as_i64()?)))
            .collect();
        (!detectors.is_empty()).then_some(detectors)
    }

    /// Read a target from a JSON file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TargetError> {
        let bytes = fs::read(path).map_err(TargetError::Io)?;
        Self::from_json(bytes)
    }

    /// Read target JSON and validate the tables passed to the native compiler.
    pub fn from_json(json: impl AsRef<[u8]>) -> Result<Self, TargetError> {
        Self::from_json_bytes(json.as_ref())
    }

    fn from_json_bytes(json: &[u8]) -> Result<Self, TargetError> {
        let mut document: Value = serde_json::from_slice(json).map_err(TargetError::Json)?;
        let format = document
            .get("format")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("format must be a string"))?;
        if format != FORMAT {
            return Err(TargetError::UnsupportedFormat(format.to_owned()));
        }
        let wire = WireTarget::deserialize(&document).map_err(TargetError::Json)?;
        validate_document(&document)?;
        check_clock(wire.clock_ghz, &wire.clock_ratio)?;

        let ids = &wire.carrier_ids;
        if ids.first().is_some_and(|id| *id < 0) || ids.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid(
                "carrier_ids must be increasing nonnegative indices",
            ));
        }
        let carrier_count = ids
            .iter()
            .zip(0..)
            .take_while(|(id, index)| **id == *index)
            .count();
        if wire.carrier_count != carrier_count {
            return Err(invalid(
                "carrier_count does not match the contiguous prefix of carrier_ids",
            ));
        }
        if wire.layout.iter().any(|id| ids.binary_search(id).is_err())
            || wire.layout.iter().collect::<BTreeSet<_>>().len() != wire.layout.len()
        {
            return Err(invalid("layout must contain distinct physical carrier IDs"));
        }

        validate_coupling_lines(&document, ids)?;

        let derived = wire.derived_numeric;
        let qudit_frequencies_hz = resolve_frequencies(
            "qudit_frequencies_hz",
            ids,
            wire.qudit_frequencies_hz,
            derived.qudit_frequencies_hz,
        )?;
        let readout_frequencies_hz = resolve_frequencies(
            "readout_frequencies_hz",
            ids,
            wire.readout_frequencies_hz,
            derived.readout_frequencies_hz,
        )?;
        let tones = resolve_tones(ids, wire.line_tones, derived.line_tones)?;
        let grids = resolve_grids(ids, wire.line_grids)?;
        if !wire.readout_depletion_ns.is_empty()
            && (wire.readout_depletion_ns.len() != readout_frequencies_hz.len()
                || wire
                    .readout_depletion_ns
                    .iter()
                    .any(|value| !value.is_finite() || *value < 0.0))
        {
            return Err(invalid(
                "readout depletion times must cover the frequency table and be finite and nonnegative",
            ));
        }
        let first_transition_carriers = wire
            .gate_calibrations
            .iter()
            .filter(|row| row.transition == [0, 1])
            .map(|row| row.qudit as usize)
            .filter(|&carrier| carrier < carrier_count)
            .max()
            .map_or(0, |last| last + 1);
        let mut first_transition_gates = vec![[None; GATE_COUNT]; first_transition_carriers];
        let mut gate_calibrations = BTreeMap::new();
        for row in wire.gate_calibrations {
            let [lower, upper] = row.transition;
            if ids.binary_search(&row.qudit).is_err()
                || lower < 0
                || upper <= lower
                || !row.pulse.valid_for(row.gate)
            {
                return Err(invalid(format!(
                    "invalid or duplicate {:?} calibration for carrier {}",
                    row.gate, row.qudit
                )));
            }
            let previous = if row.transition == [0, 1]
                && let Some(gates) = first_transition_gates.get_mut(row.qudit as usize)
                && let Some(gate) = gates.get_mut(row.gate as usize)
            {
                gate.replace(row.pulse)
            } else {
                gate_calibrations.insert((row.qudit, row.gate, row.transition), row.pulse)
            };
            if previous.is_some() {
                return Err(invalid(format!(
                    "invalid or duplicate {:?} calibration for carrier {}",
                    row.gate, row.qudit
                )));
            }
        }
        // A flattened Serde visitor buffers unknown fields and cannot retain
        // a controller ratio wider than u64. Read the scheduling fields
        // directly, leaving the arbitrary-precision metadata in the document.
        let schedule = ScheduleSettings::deserialize(&document["control_system"])
            .map_err(TargetError::Json)?;
        let native = wire.control_system.native;
        if schedule.drive_lanes <= 0
            || schedule.readout_lanes <= 0
            || schedule.readout_latency_cycles < 0
            || schedule.line_switch_penalty_cycles < 0
        {
            return Err(invalid(
                "control_system contains invalid scheduling scalars",
            ));
        }

        // Keep the key for canonical serialization and share the rest of the
        // target when a caller replaces its definitions.
        document["calibration_definitions"] = Value::Null;
        let has_readout_choices = controller_lines(&document["control_system"], "readout_lines")
            .any(|line| !line["name"].is_null() || !line["transition"].is_null());
        let has_drive_line_calibrations =
            controller_lines(&document["control_system"], "drive_lines")
                .any(|line| !line["calibrations"].is_null());
        let has_instruction_limits =
            crate::compiler::has_instruction_limits(&document["control_system"]);
        Ok(Self {
            calibration_definitions: Arc::new(wire.calibration_definitions),
            bare_unit_reference_hz: None,
            acquisition_timing: Default::default(),
            shot_hardware: crate::compiler::ShotHardware::from_target(
                &document["control_system"],
                &wire.readout_depletion_ns,
            )
            .map(Arc::new),
            system_readout_crosstalk: None,
            linear_drives: None,
            rabi_responses: Default::default(),
            motion: None,
            data: Arc::new(TargetData {
                document,
                system_name: String::new(),
                carrier_count,
                carrier_ids: wire.carrier_ids,
                clock_ghz: wire.clock_ghz,
                clock_ratio: wire.clock_ratio,
                layout: wire.layout,
                own_carrier: wire.own_carrier,
                qudit_frequencies_hz,
                readout_frequencies_hz,
                readout_depletion_ns: wire.readout_depletion_ns,
                tones,
                grids,
                schedule,
                native_control: native,
                has_readout_choices,
                has_drive_line_calibrations,
                has_instruction_limits,
                first_transition_gates,
                gate_calibrations,
                line_components: None,
            }),
        })
    }

    /// Return the canonical `cudaq-pulse.target/1` JSON without a trailing newline.
    pub fn canonical_json(&self) -> String {
        let mut result = String::new();
        let fields = self.data.document.as_object().expect("validated target");
        write_json_object(fields, &mut result, |key, value, out| {
            if key == "calibration_definitions" {
                out.push('{');
                for (index, (name, source)) in self.calibration_definitions.iter().enumerate() {
                    if index != 0 {
                        out.push(',');
                    }
                    write_string(name, out);
                    out.push(':');
                    write_string(source, out);
                }
                out.push('}');
            } else {
                write_json(value, out);
            }
        });
        result
    }

    pub(crate) fn same_recording_document(&self, other: &Self) -> bool {
        (Arc::ptr_eq(&self.data, &other.data) || self.data.document == other.data.document)
            && (Arc::ptr_eq(
                &self.calibration_definitions,
                &other.calibration_definitions,
            ) || self.calibration_definitions == other.calibration_definitions)
            && self.rabi_responses.same_as(&other.rabi_responses)
            && self.same_move_rules(other)
    }

    /// The program clock in GHz.
    pub fn clock_ghz(&self) -> f64 {
        self.data.clock_ghz
    }

    /// The exact program clock numerator and denominator as decimal integers.
    pub fn clock_ratio(&self) -> [&str; 2] {
        [
            self.data.clock_ratio[0].as_str(),
            self.data.clock_ratio[1].as_str(),
        ]
    }

    /// Length of the contiguous prefix of physical carrier IDs starting at zero.
    pub fn carrier_count(&self) -> usize {
        self.data.carrier_count
    }

    /// The sorted physical carrier IDs, including those past a gap.
    pub fn carrier_ids(&self) -> &[i64] {
        &self.data.carrier_ids
    }

    /// Physical carrier IDs in logical register order.
    pub fn layout(&self) -> &[i64] {
        &self.data.layout
    }

    /// Whether any qudit uses its own carrier.
    pub fn has_own_carrier(&self) -> bool {
        self.data.own_carrier
    }

    /// Dense resolved 0–1 transition frequencies in Hz.
    pub fn qudit_frequencies_hz(&self) -> &[f64] {
        &self.data.qudit_frequencies_hz
    }

    pub(crate) fn set_unit_warning_carriers(&mut self, carriers: impl Iterator<Item = f64>) {
        self.bare_unit_reference_hz = Some(self.lowest_carrier_or_clock(carriers));
    }

    pub(crate) fn system_readout_crosstalk(&self) -> Option<Arc<SystemReadoutCrosstalk>> {
        self.system_readout_crosstalk.clone()
    }

    pub(crate) fn set_system_readout_crosstalk(
        &mut self,
        data: Option<Arc<SystemReadoutCrosstalk>>,
    ) {
        self.system_readout_crosstalk = data;
    }

    pub(crate) fn simulation_defaults(&self, carrier: i64) -> Option<SimulationCarrierDefaults> {
        self.carrier_ids().binary_search(&carrier).ok()?;
        Some(
            self.shot_hardware
                .as_ref()
                .and_then(|hardware| hardware.simulation_defaults(carrier))
                .unwrap_or(SimulationCarrierDefaults {
                    levels: crate::system::ModelKind::Generic.default_levels(),
                    thermal_population: 0.0,
                    t1_ns: Some(0.0),
                    t2_ns: Some(0.0),
                    t2_echo_ns: None,
                    bare_frequency_hz: self.qudit_frequencies_hz()[carrier as usize],
                    anharmonicity_hz: 0.0,
                }),
        )
    }

    pub(crate) fn simulation_transition_decay(
        &self,
        carrier: i64,
    ) -> Option<&SimulationTransitionDecay> {
        self.shot_hardware
            .as_ref()?
            .simulation_transition_decay(carrier)
    }

    pub(crate) fn simulation_interactions(&self) -> Option<&SimulationInteractions> {
        self.shot_hardware
            .as_ref()?
            .simulation_interactions
            .as_ref()
    }

    pub(crate) fn simulation_frequency_reference(&self) -> Option<SimulationFrequencyReference> {
        self.simulation_interactions()
            .map(|model| model.reference)
            .or_else(|| {
                self.has_own_carrier()
                    .then_some(SimulationFrequencyReference::OwnCarrier)
            })
    }

    pub(crate) fn simulation_readout(
        &self,
        carrier: i64,
    ) -> Option<&crate::simulation::SystemReadout> {
        self.shot_hardware.as_ref()?.simulation_readout(carrier)
    }

    pub(crate) fn set_shot_system(&mut self, system: &crate::system::QuantumSystem) {
        let hardware = self.shot_hardware.get_or_insert_with(Default::default);
        Arc::make_mut(hardware).set_system(system);
        self.rabi_responses = system.rabi_responses().clone();
    }

    pub(crate) fn unit_warning_carrier_hz(&self) -> f64 {
        self.bare_unit_reference_hz.unwrap_or_else(|| {
            self.lowest_carrier_or_clock(self.qudit_frequencies_hz().iter().copied())
        })
    }

    fn lowest_carrier_or_clock(&self, carriers: impl Iterator<Item = f64>) -> f64 {
        carriers
            .filter(|frequency| *frequency > 0.0)
            .reduce(f64::min)
            .unwrap_or(self.clock_ghz() * 1e9)
    }

    /// Dense resolved readout frequencies in Hz.
    pub fn readout_frequencies_hz(&self) -> &[f64] {
        &self.data.readout_frequencies_hz
    }

    /// Readout depletion in ns, indexed by carrier. An empty table means zero.
    pub fn readout_depletion_ns(&self) -> &[f64] {
        &self.data.readout_depletion_ns
    }

    /// Frequencies of the transitions available on a drive or readout line.
    pub fn line_tones(&self, qudit: i64, role: LineRole) -> Option<&LineTones> {
        self.data.tones.get(&(qudit, role == LineRole::Readout))
    }

    /// Cycle grid and sample rate for a drive or readout line.
    pub fn line_grid(&self, qudit: i64, role: LineRole) -> Option<LineGrid> {
        self.data.grids.get(&(qudit, role)).copied()
    }

    pub(crate) fn declared_delay_lines(&self) -> impl Iterator<Item = (LineRole, i64)> + '_ {
        let control = self.export_control_system();
        [
            (LineRole::Drive, "drive_lines"),
            (LineRole::Readout, "readout_lines"),
        ]
        .into_iter()
        .flat_map(move |(role, field)| {
            controller_lines(control, field)
                .filter(|line| line["delay_ns"].as_f64().is_some_and(|delay| delay > 0.0))
                .flat_map(move |line| line_carriers(line).map(move |qudit| (role, qudit)))
        })
    }

    /// Scheduling defaults read from the control system.
    pub fn schedule_settings(&self) -> ScheduleSettings {
        self.data.schedule
    }

    pub(crate) fn native_control(&self) -> &ControlAttributes {
        &self.data.native_control
    }

    /// Pulse MLIR text of each named calibration definition.
    pub fn calibration_definitions(&self) -> &BTreeMap<String, String> {
        &self.calibration_definitions
    }

    pub(crate) fn replace_layout(&mut self, layout: &[i64]) {
        let data = Arc::make_mut(&mut self.data);
        data.document["layout"] = serde_json::json!(layout);
        data.layout = layout.to_vec();
    }

    pub(crate) fn replace_calibration_definitions(
        &mut self,
        definitions: BTreeMap<String, String>,
    ) {
        self.calibration_definitions = Arc::new(definitions);
    }

    /// Get the resolved gate pulse for a physical carrier and transition.
    #[doc = include_str!("python_links/Target/gate_calibration.md")]
    #[inline]
    pub fn gate_calibration(
        &self,
        qudit: i64,
        gate: Gate,
        transition: [i64; 2],
    ) -> Option<GateCalibration> {
        if transition == [0, 1]
            && let Some(gates) = self.data.first_transition_gates.get(qudit as usize)
            && let Some(Some(pulse)) = gates.get(gate as usize)
        {
            return Some(*pulse);
        }
        if let Some(pulse) = self.data.gate_calibrations.get(&(qudit, gate, transition)) {
            return Some(*pulse);
        }
        let [lower, upper] = transition;
        if self.data.carrier_ids.binary_search(&qudit).is_err() || lower < 0 || upper <= lower {
            return None;
        }
        let phase_rad = gate.default_virtual_phase()?;
        Some(GateCalibration::VirtualZ { phase_rad })
    }
}

fn controller_lines<'a>(
    control: &'a Value,
    field: &'static str,
) -> impl Iterator<Item = &'a Value> {
    control["controllers"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(move |controller| controller["limits"][field].as_array().into_iter().flatten())
}

pub(crate) fn line_carriers(line: &Value) -> impl Iterator<Item = i64> {
    line.as_i64()
        .or_else(|| line["qudit"].as_i64())
        .into_iter()
        .chain(
            line["qudits"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_i64),
        )
}

fn without_line_delays(document: &Value) -> Value {
    let mut result = document.clone();
    let control = result["control_system"]
        .as_object_mut()
        .expect("validated control system");
    if let Some(native) = control.get_mut("native").and_then(Value::as_object_mut) {
        native.remove("lines");
        if native
            .values()
            .all(|value| value.as_array().is_some_and(Vec::is_empty))
        {
            control.remove("native");
        }
    }
    for controller in control
        .get_mut("controllers")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        for field in ["drive_lines", "readout_lines"] {
            for line in controller
                .get_mut("limits")
                .and_then(|limits| limits.get_mut(field))
                .and_then(Value::as_array_mut)
                .into_iter()
                .flatten()
            {
                if let Some(fields) = line.as_object_mut() {
                    fields.remove("delay_ns");
                    if fields.len() == 1
                        && let Some(carrier) = fields.get("qudit")
                    {
                        *line = carrier.clone();
                    }
                }
            }
        }
    }
    result
}

fn check_clock(clock: f64, ratio: &[Number; 2]) -> Result<(), TargetError> {
    if !clock.is_finite() || clock <= 0.0 {
        return Err(invalid("clock_ghz must be finite and positive"));
    }
    let bits = clock.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let mantissa = (bits & ((1 << 52) - 1)) | if exponent == 0 { 0 } else { 1 << 52 };
    let zeros = mantissa.trailing_zeros();
    let power = exponent.max(1) - 1075 + zeros as i32;
    let numerator = integer_with_shift(mantissa >> zeros, power.max(0) as u32);
    let denominator = integer_with_shift(1, (-power).max(0) as u32);
    if ratio[0].as_str() != numerator || ratio[1].as_str() != denominator {
        return Err(invalid(
            "clock_ratio does not equal the exact clock_ghz ratio",
        ));
    }
    Ok(())
}

fn integer_with_shift(integer: u64, shift: u32) -> String {
    if let Some(result) = (1_u128)
        .checked_shl(shift)
        .and_then(|power| power.checked_mul(integer.into()))
    {
        return result.to_string();
    }

    // A Python float ratio can exceed u128. Double the little-endian
    // decimal digits when its exponent cannot fit in a native integer.
    let mut digits = integer
        .to_string()
        .bytes()
        .rev()
        .map(|b| b - b'0')
        .collect::<Vec<_>>();
    for _ in 0..shift {
        let mut carry = 0;
        for digit in &mut digits {
            let value = 2 * *digit + carry;
            *digit = value % 10;
            carry = value / 10;
        }
        if carry != 0 {
            digits.push(carry);
        }
    }
    digits
        .into_iter()
        .rev()
        .map(|digit| char::from(b'0' + digit))
        .collect()
}

fn resolve_frequencies(
    name: &str,
    ids: &[i64],
    mut frequencies: Vec<Option<f64>>,
    derived: Vec<Frequency>,
) -> Result<Vec<f64>, TargetError> {
    let size = ids.last().map_or(0, |id| *id as usize + 1);
    if frequencies.len() != size {
        return Err(invalid(format!(
            "{name} must extend to the last carrier ID"
        )));
    }
    for row in derived {
        if ids.binary_search(&row.qudit).is_err() || frequencies[row.qudit as usize].is_some() {
            return Err(invalid(format!(
                "unexpected derived {name} value for carrier {}",
                row.qudit
            )));
        }
        frequencies[row.qudit as usize] = Some(row.frequency_hz);
    }
    // The target/1 tables also carry signed shared-reference offsets. The
    // system-file reader checks the sign of absolute frequencies before export.
    frequencies
        .into_iter()
        .zip(0..)
        .map(|(frequency, id)| match frequency {
            Some(value)
                if value.is_finite() && (value == 0.0 || ids.binary_search(&id).is_ok()) =>
            {
                Ok(value)
            }
            _ => Err(invalid(format!(
                "invalid or unresolved {name} value for carrier {id}"
            ))),
        })
        .collect()
}

fn valid_transition([low, high]: [i64; 2]) -> bool {
    0 <= low && low < high
}

fn resolve_tones(
    ids: &[i64],
    rows: Vec<ToneRow>,
    derived: Vec<DerivedTone>,
) -> Result<BTreeMap<(i64, bool), LineTones>, TargetError> {
    let mut replacements = BTreeMap::new();
    for tone in derived {
        let key = (tone.qudit, tone.is_readout, tone.transition);
        if replacements.insert(key, tone.frequency_hz).is_some() {
            return Err(invalid(format!("duplicate derived line tone {key:?}")));
        }
    }

    let mut result = BTreeMap::new();
    for row in rows {
        if ids.binary_search(&row.qudit).is_err() || !valid_transition(row.default_transition) {
            return Err(invalid(format!(
                "invalid line tone row for carrier {}",
                row.qudit
            )));
        }
        let mut frequencies_hz = BTreeMap::new();
        for tone in row.tones {
            let key = (row.qudit, row.is_readout, tone.transition);
            let replacement = replacements.remove(&key);
            let frequency = match (tone.frequency_hz, replacement) {
                (Some(frequency), None) | (None, Some(frequency)) => frequency,
                _ => {
                    return Err(invalid(format!(
                        "missing or duplicate frequency for line tone {key:?}"
                    )));
                }
            };
            if !valid_transition(tone.transition)
                || !frequency.is_finite()
                || frequencies_hz.insert(tone.transition, frequency).is_some()
            {
                return Err(invalid(format!("invalid or duplicate line tone {key:?}")));
            }
        }
        let key = (row.qudit, row.is_readout);
        let tones = LineTones {
            default_transition: row.default_transition,
            frequencies_hz,
        };
        if result.insert(key, tones).is_some() {
            return Err(invalid(format!("duplicate line tone row {key:?}")));
        }
    }
    if !replacements.is_empty() || result.len() != 2 * ids.len() {
        return Err(invalid(
            "incomplete line tone table or unused derived tones",
        ));
    }
    Ok(result)
}

fn resolve_grids(
    ids: &[i64],
    rows: Vec<GridRow>,
) -> Result<BTreeMap<(i64, LineRole), LineGrid>, TargetError> {
    let mut result = BTreeMap::new();
    for row in rows {
        if ids.binary_search(&row.qudit).is_err()
            || row.grid.grid_cycles == 0
            || row.grid.sample_rate.contains(&0)
            || result.insert((row.qudit, row.role), row.grid).is_some()
        {
            return Err(invalid(format!(
                "invalid or duplicate line grid for carrier {}",
                row.qudit
            )));
        }
    }
    if result.len() != 2 * ids.len() {
        return Err(invalid("incomplete line grid table"));
    }
    Ok(result)
}

fn float_lexeme(number: &Number) -> bool {
    number.as_str().contains(['.', 'e', 'E'])
}

fn positive_target_integer(value: &Value) -> bool {
    // Python's clock and sampling ratios are exact integers. Whether a
    // particular ratio fits the native scheduler is checked when it is used.
    value.as_number().is_some_and(|number| {
        !float_lexeme(number) && !number.as_str().starts_with('-') && number.as_str() != "0"
    })
}

fn validate_controller_timing(row: &Value, path: fmt::Arguments<'_>) -> Result<(), TargetError> {
    if !row.is_object() {
        return Err(invalid(format!("{path} must be an object")));
    }
    if let Some(grid) = row.get("grid_cycles")
        && !positive_target_integer(grid)
    {
        return Err(invalid(format!(
            "{path}.grid_cycles must be a positive integer"
        )));
    }
    for key in ["clock_ratio", "sample_rate", "samples_per_controller_cycle"] {
        if let Some(ratio) = row.get(key)
            && !ratio
                .as_array()
                .is_some_and(|parts| parts.len() == 2 && parts.iter().all(positive_target_integer))
        {
            return Err(invalid(format!(
                "{path}.{key} must be a ratio of two positive integers"
            )));
        }
    }
    if let Some(limits) = row.get("limits") {
        if !limits.is_object() {
            return Err(invalid(format!("{path}.limits must be an object")));
        }
        for key in ["clock_ghz", "sample_rate_ghz"] {
            let setting = &limits[key];
            if !setting.is_null()
                && !setting
                    .as_f64()
                    .is_some_and(|value| value.is_finite() && value > 0.0)
            {
                return Err(invalid(format!(
                    "{path}.limits.{key} must be finite and positive"
                )));
            }
        }
        if let Some(timestep) = limits.get("cycles_per_timestep")
            && !positive_target_integer(timestep)
        {
            return Err(invalid(format!(
                "{path}.limits.cycles_per_timestep must be a positive integer"
            )));
        }
    }
    Ok(())
}

fn validate_drive_bounds(fields: &Value, path: impl fmt::Display) -> Result<(), TargetError> {
    for (key, allows_zero) in [
        ("max_slew_per_ns", false),
        ("max_frequency_offset_hz", true),
    ] {
        let value = &fields[key];
        // The Python writer uses "inf" for a stated, unlimited bound.
        if value.is_null() || value.as_str() == Some("inf") {
            continue;
        }
        if !value.as_f64().is_some_and(|bound| {
            bound.is_finite() && (bound > 0.0 || (allows_zero && bound == 0.0))
        }) {
            let bound = if allows_zero {
                "nonnegative"
            } else {
                "positive"
            };
            return Err(invalid(format!(
                "{path}.{key} must be a {bound} number, \"inf\", or null"
            )));
        }
    }
    Ok(())
}

fn validate_coupling_lines(document: &Value, carriers: &[i64]) -> Result<(), TargetError> {
    let coupling = document["coupling_lines"]
        .as_array()
        .ok_or_else(|| invalid("coupling_lines must be an array"))?;
    let controller_count = document["control_system"]["controllers"]
        .as_array()
        .map_or(0, Vec::len);
    let mut reached = BTreeSet::new();
    for (index, line) in coupling.iter().enumerate() {
        if !line.is_object() {
            return Err(invalid(format!(
                "coupling_lines[{index}] must be an object"
            )));
        }
        let controller = &line["controller"];
        if !controller.is_null()
            && controller
                .as_u64()
                .is_none_or(|controller| controller >= controller_count as u64)
        {
            return Err(invalid(format!(
                "coupling_lines[{index}].controller must identify a controller or be null"
            )));
        }
        let members = line["qudits"]
            .as_array()
            .and_then(|items| items.iter().map(Value::as_i64).collect::<Option<Vec<_>>>());
        let Some(members) = members.filter(|members| {
            (1..=2).contains(&members.len())
                && members.windows(2).all(|pair| pair[0] < pair[1])
                && members.iter().all(|id| carriers.binary_search(id).is_ok())
        }) else {
            return Err(invalid(format!(
                "coupling_lines[{index}].qudits must list one or two distinct physical carriers in ascending order"
            )));
        };
        if !reached.insert((members[0], members.get(1).copied())) {
            return Err(invalid(format!(
                "coupling_lines[{index}].qudits names a coupling output already present"
            )));
        }
        let limits = &line["limits"];
        if !limits.is_null() {
            if !limits.is_object() {
                return Err(invalid(format!(
                    "coupling_lines[{index}].limits must be an object or null"
                )));
            }
            let options = CouplingLineOptions::deserialize(limits)
                .map_err(|error| invalid(format!("coupling_lines[{index}].limits: {error}")))?;
            CouplingLine::new(members, options)
                .map_err(|error| invalid(format!("coupling_lines[{index}].limits: {error}")))?;
            if options.delay_ns != 0.0 {
                return Err(invalid(format!(
                    "coupling_lines[{index}].limits.delay_ns must be zero in {FORMAT}"
                )));
            }
        }
        // A missing grid or a zero grid inherits the controller grid.
        let grid = &line["grid_cycles"];
        if !grid.is_null() && grid.as_i64().is_none_or(|cycles| cycles < 0) {
            return Err(invalid(format!(
                "coupling_lines[{index}].grid_cycles must be a nonnegative integer"
            )));
        }
        let rate = &line["sample_rate"];
        if !rate.is_null()
            && !rate.as_array().is_some_and(|parts| {
                parts.len() == 2
                    && parts
                        .iter()
                        .all(|part| part.as_i64().is_some_and(|n| n > 0))
            })
        {
            return Err(invalid(format!(
                "coupling_lines[{index}].sample_rate must be a ratio of two positive integers"
            )));
        }
    }
    Ok(())
}

fn validate_document(document: &Value) -> Result<(), TargetError> {
    for key in ["move_lines", "sites"] {
        if !document.get(key).is_some_and(Value::is_array) {
            return Err(invalid(format!("{key} must be an array")));
        }
    }
    let control = &document["control_system"];
    let controllers = control["controllers"]
        .as_array()
        .ok_or_else(|| invalid("control_system.controllers must be an array"))?;
    for key in ["links", "line_owners"] {
        if !control.get(key).is_some_and(Value::is_array) {
            return Err(invalid(format!("control_system.{key} must be an array")));
        }
    }
    let reference = &control["reference_clock_ghz"];
    if !reference.is_null()
        && !reference
            .as_f64()
            .is_some_and(|clock| clock.is_finite() && clock > 0.0)
    {
        return Err(invalid(
            "control_system.reference_clock_ghz must be finite and positive",
        ));
    }
    for key in ["max_concurrent_drives", "max_concurrent_readouts"] {
        let lanes = &control[key];
        if !lanes.is_null() && lanes.as_i64().is_none_or(|lanes| lanes <= 0) {
            return Err(invalid(format!(
                "control_system.{key} must be a positive integer"
            )));
        }
    }
    for (controller, row) in controllers.iter().enumerate() {
        validate_controller_timing(
            row,
            format_args!("control_system.controllers[{controller}]"),
        )?;
        let limits = &row["limits"];
        validate_drive_bounds(
            limits,
            format_args!("control_system.controllers[{controller}].limits"),
        )?;
        if let Some(lines) = limits["drive_lines"].as_array() {
            for (line, row) in lines.iter().enumerate() {
                validate_drive_bounds(
                    row,
                    format_args!(
                        "control_system.controllers[{controller}].limits.drive_lines[{line}]"
                    ),
                )?;
            }
        }
    }
    if !document.get("zones").is_some_and(Value::is_object) {
        return Err(invalid("zones must be an object"));
    }
    for key in ["written_by", "system_format"] {
        if !document.get(key).is_some_and(Value::is_string) {
            return Err(invalid(format!("{key} must be a string")));
        }
    }
    validate_numbers(document)
}

fn validate_numbers(value: &Value) -> Result<(), TargetError> {
    match value {
        Value::Array(items) => items.iter().try_for_each(validate_numbers),
        Value::Object(fields) => fields.values().try_for_each(validate_numbers),
        Value::Number(n) if float_lexeme(n) && !n.as_f64().is_some_and(f64::is_finite) => {
            Err(invalid("non-finite floating-point value"))
        }
        _ => Ok(()),
    }
}

pub(crate) fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
        Value::Number(number) if float_lexeme(number) => {
            write_python_float(number.as_f64().expect("target floats are validated"), out);
        }
        Value::Number(number) => out.push_str(if number.as_str() == "-0" {
            "0"
        } else {
            number.as_str()
        }),
        Value::String(value) => write_string(value, out),
        Value::Array(values) => {
            out.push('[');
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    out.push(',');
                }
                write_json(value, out);
            }
            out.push(']');
        }
        Value::Object(fields) => {
            write_json_object(fields, out, |_, value, out| write_json(value, out));
        }
    }
}

fn write_json_object(
    fields: &serde_json::Map<String, Value>,
    out: &mut String,
    write_field: impl Fn(&str, &Value, &mut String),
) {
    out.push('{');
    // Sort explicitly to keep the representation stable even when
    // serde_json's preserve_order feature is enabled by a caller.
    let mut fields = fields.iter().collect::<Vec<_>>();
    fields.sort_unstable_by_key(|(key, _)| *key);
    for (index, (key, value)) in fields.into_iter().enumerate() {
        if index != 0 {
            out.push(',');
        }
        write_string(key, out);
        out.push(':');
        write_field(key, value, out);
    }
    out.push('}');
}

fn write_string(value: &str, out: &mut String) {
    out.push('"');
    for unit in value.encode_utf16() {
        match unit {
            0x22 => out.push_str("\\\""),
            0x5c => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x09 => out.push_str("\\t"),
            0x0a => out.push_str("\\n"),
            0x0c => out.push_str("\\f"),
            0x0d => out.push_str("\\r"),
            0x20..=0x7e => out.push(char::from(unit as u8)),
            _ => write!(out, "\\u{unit:04x}").expect("writing to a String"),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn target_rejects_invalid_controller_limits_and_coupling_grids() {
        let source = include_str!("../../../docs/rust/targets/coupling_lines_transmons_wired.json");
        let original: Value = serde_json::from_str(source).unwrap();
        Target::from_json(original.to_string()).unwrap();

        for (path, value) in [
            ("/control_system/reference_clock_ghz", json!(-1)),
            ("/control_system/reference_clock_ghz", json!(0)),
            ("/control_system/max_concurrent_drives", json!(-1)),
            ("/control_system/max_concurrent_drives", json!(1.0)),
            ("/control_system/max_concurrent_drives", json!(1e300)),
            ("/control_system/max_concurrent_readouts", json!(0)),
            ("/control_system/max_concurrent_readouts", json!(u64::MAX)),
            ("/coupling_lines/0/grid_cycles", json!(-1)),
            ("/coupling_lines/0/grid_cycles", json!(1e300)),
            ("/coupling_lines/0/sample_rate", json!(1e300)),
            ("/coupling_lines/0/sample_rate", json!([1, 0])),
            ("/coupling_lines/0/sample_rate", json!([1, -1])),
        ] {
            let mut document = original.clone();
            *document.pointer_mut(path).unwrap() = value;
            let err = Target::from_json(document.to_string()).unwrap_err();
            let field = path.rsplit('/').next().unwrap();
            assert!(err.to_string().contains(field), "{path}: {err}");
        }
    }

    #[test]
    fn target_rejects_invalid_coupling_members_and_limits() {
        let source = include_str!("../../../docs/rust/targets/coupling_lines_transmons_wired.json");
        let original: Value = serde_json::from_str(source).unwrap();
        for (field, value) in [
            ("qudits", json!([])),
            ("qudits", json!([14, 14])),
            ("qudits", json!([15, 14])),
            ("qudits", json!([14, 77])),
            ("qudits", json!([14, 15, 16])),
            ("controller", json!(1)),
            ("controller", json!(-1)),
            ("limits", json!([])),
            ("limits", json!([-0.25, 0.5])),
            ("limits", json!({"amplitude_per_volt": 0.0})),
            ("limits", json!({"max_volts": 0.5})),
            (
                "limits",
                json!({"amplitude_per_volt": -0.25, "max_volts_per_ns": -0.01}),
            ),
            ("limits", json!({"delay_ns": 1.0})),
        ] {
            let mut document = original.clone();
            document["coupling_lines"][0][field] = value;
            let Err(err) = Target::from_json(document.to_string()) else {
                panic!("accepted invalid coupling_lines[0].{field}");
            };
            assert!(
                err.to_string()
                    .contains(&format!("coupling_lines[0].{field}")),
                "{err}"
            );
        }

        let mut document = original.clone();
        let rows = document["coupling_lines"].as_array_mut().unwrap();
        rows.push(rows[0].clone());
        assert!(Target::from_json(document.to_string()).is_err());

        let mut document = original;
        document["coupling_lines"][0]["limits"] =
            json!({"amplitude_per_volt": -0.25, "max_volts": null});
        document["control_system"]["controllers"][0]["limits"]["max_slew_per_ns"] = json!("inf");
        Target::from_json(document.to_string()).unwrap();
        document["coupling_lines"][0]["limits"] = json!({});
        Target::from_json(document.to_string()).unwrap();
        document["coupling_lines"][0]["limits"] = Value::Null;
        Target::from_json(document.to_string()).unwrap();
    }

    #[test]
    fn target_preserves_signed_offsets_from_python() {
        let source = include_str!("../../../tests/parity/systems/offset.target.json");
        let target = Target::from_json(source).unwrap();
        let original: Value = serde_json::from_str(source).unwrap();
        for (field, actual) in [
            ("qudit_frequencies_hz", target.qudit_frequencies_hz()),
            ("readout_frequencies_hz", target.readout_frequencies_hz()),
        ] {
            let offset = original[field][0].as_f64().unwrap();
            assert!(offset < 0.0);
            assert_eq!(actual[0], offset);
        }
    }

    #[test]
    fn target_rejects_drag_rotations_that_disagree_with_the_authored_phase() {
        let source = include_str!("../../../tests/parity/targets/transmon_surface17.json");
        let original: Value = serde_json::from_str(source).unwrap();
        for invalid_rotation in [[0.0, 0.0], [0.0, 0.5], [1.0, 0.0], [0.0, -1.0]] {
            let mut document = original.clone();
            let rows = document["gate_calibrations"].as_array_mut().unwrap();
            let y = rows
                .iter_mut()
                .find(|row| row["gate"] == "y" && row["pulse"]["phase_rotation"].is_array())
                .unwrap();
            y["pulse"]["phase_rotation"] = json!(invalid_rotation);
            let err = Target::from_json(document.to_string()).unwrap_err();
            assert!(err.to_string().contains("Y calibration"));
        }
    }

    #[test]
    fn calibration_lookup_preserves_resolved_rows_and_rejects_duplicates() {
        let source = include_str!("../../../tests/parity/targets/transmon_surface17.json");
        let target = Target::from_json(source).unwrap();
        let mut document: Value = serde_json::from_str(source).unwrap();
        let rows = document["gate_calibrations"].as_array_mut().unwrap();
        for value in rows.iter() {
            let row = GateCalibrationRow::deserialize(value).unwrap();
            assert_eq!(
                target.gate_calibration(row.qudit, row.gate, row.transition),
                Some(row.pulse)
            );
        }
        assert_eq!(target.gate_calibration(-1, Gate::X, [0, 1]), None);
        rows.push(rows[0].clone());
        assert!(Target::from_json(serde_json::to_vec(&document).unwrap()).is_err());
    }
}
