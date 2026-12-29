// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    mem,
    sync::Arc,
};

use cudaq_pulse_sys as sys;
use serde::Deserialize;

use super::{AllocatedLine, Buffer, Module, TableStrings, check_status, controller_selector};
use crate::{
    Error, LineRole, Segment,
    export::{ExportOptions, Expression, LineRole as ExportLineRole, Scalar, Waveform},
};

mod display;
mod instructions;
// Keep the full validated summary for parity with the native check walk.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) mod timed;

pub(crate) use instructions::{InstructionEvent, InstructionKind};

pub(crate) fn independent_timelines(
    line_count: usize,
    pulses: impl Iterator<Item = Option<(usize, i64)>>,
) -> bool {
    let mut roots: Vec<_> = (0..line_count).collect();
    let mut used = BTreeSet::new();
    let mut segments = BTreeMap::new();
    for pulse in pulses {
        let Some((line, segment)) = pulse.filter(|&(line, _)| line < line_count) else {
            return true;
        };
        used.insert(line);
        if segment > 0 {
            // Noninitial segments identify lines that can wait together.
            let other = *segments.entry(segment).or_insert(line);
            let root = timeline_root(&mut roots, line);
            let other = timeline_root(&mut roots, other);
            roots[root] = other;
        }
    }
    if !segments.is_empty()
        && let Some(&first) = used.first()
    {
        let root = timeline_root(&mut roots, first);
        return used
            .into_iter()
            .any(|line| timeline_root(&mut roots, line) != root);
    }
    false
}

fn timeline_root(roots: &mut [usize], mut line: usize) -> usize {
    while roots[line] != line {
        roots[line] = roots[roots[line]];
        line = roots[line];
    }
    line
}

/// An owned snapshot of controller events and acquisitions in a scheduled program.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/Detail.md")]
pub struct Detail {
    /// Program clock rate in gigahertz.
    #[doc = include_str!("../python_links/Detail/clock_ghz.md")]
    pub clock_ghz: f64,
    /// Controller lines indexed by [`Pulse::line`].
    pub lines: Vec<DetailLine>,
    /// Drive, readout, and probe occurrences in controller walk order.
    pub pulses: Vec<Pulse>,
    /// Acquisition windows associated with the probe occurrences.
    #[doc = include_str!("../python_links/Detail/acquisitions.md")]
    pub acquisitions: Vec<Acquisition>,
    waveforms: Vec<Option<Waveform>>,
    records: Vec<DetailRecord>,
    expressions: Vec<DetailExpression>,
    waveform_operands: BTreeMap<usize, Vec<RuntimeWaveformOperand>>,
    selected_lines: Option<Arc<BTreeMap<usize, Option<f64>>>>,
    fine_delays: Option<BTreeMap<(LineRole, i64), f64>>,
    event_segments: Vec<i64>,
    broadcast_lines: BTreeMap<usize, Vec<i64>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct RuntimeWaveformOperand {
    node: usize,
    parameter: usize,
    expression: usize,
}

impl Detail {
    /// Lines served by this detail's controller, with their global indices and
    /// shot-start frequencies when known. A whole-program detail enumerates
    /// every acquired line.
    #[doc = include_str!("../python_links/Detail/controller_lines.md")]
    pub fn controller_lines(&self) -> impl Iterator<Item = (usize, &DetailLine, Option<f64>)> {
        self.lines.iter().enumerate().filter_map(|(index, line)| {
            let frequency = match &self.selected_lines {
                Some(lines) => *lines.get(&index)?,
                None => None,
            };
            Some((index, line, frequency))
        })
    }

    /// Physical carriers reached by a broadcast drive, in their native order.
    /// The line argument is its index in the whole program.
    pub fn broadcast_members(&self, line: usize) -> Option<&[i64]> {
        self.broadcast_lines.get(&line).map(Vec::as_slice)
    }

    /// Look up a pulse envelope or a set of acquisition weights by index.
    pub fn waveform(&self, index: usize) -> Option<&Waveform> {
        self.waveforms.get(index)?.as_ref()
    }

    /// Read pulses, waits and tone changes in controller walk order.
    #[doc = include_str!("../python_links/Detail/events.md")]
    pub fn events(&self) -> impl Iterator<Item = DetailEvent<'_>> {
        self.records.iter().filter_map(|record| match record {
            DetailRecord::Pulse(index) => self.pulses.get(*index).map(DetailEvent::Pulse),
            DetailRecord::Wait(wait) => Some(DetailEvent::Wait(wait)),
            DetailRecord::ToneChange(change) => Some(DetailEvent::ToneChange(change)),
        })
    }

    /// Read a value used by a tone change, branch condition or another expression.
    pub fn expression(&self, index: usize) -> Option<&DetailExpression> {
        self.expressions.get(index)
    }

    pub(crate) fn event_segment(&self, event: usize) -> Option<i64> {
        self.event_segments.get(event).copied()
    }

    pub(crate) fn with_line_metadata(
        mut self,
        options: &ExportOptions<'_>,
        fine_delays: Option<BTreeMap<(LineRole, i64), f64>>,
    ) -> Self {
        self.fine_delays = fine_delays;
        self.selected_lines = Some(Arc::new(
            self.lines
                .iter()
                .enumerate()
                .map(|(index, line)| {
                    let frequencies = match line.target_role() {
                        Some(LineRole::Drive) => options.drive_frequencies_hz,
                        Some(LineRole::Readout) => options.readout_frequencies_hz,
                        None => &[],
                    };
                    let frequency = line
                        .qudit
                        .and_then(|qudit| usize::try_from(qudit).ok())
                        .and_then(|qudit| frequencies.get(qudit))
                        .copied()
                        .filter(|frequency| frequency.is_finite());
                    (index, frequency)
                })
                .collect(),
        ));
        self
    }

    pub(crate) fn with_broadcast_lines(
        mut self,
        allocated: Vec<AllocatedLine>,
    ) -> Result<Self, Error> {
        if !allocated
            .iter()
            .any(|line| line.role == ExportLineRole::Drive && line.qudits.len() > 1)
        {
            return Ok(self);
        }
        let mut allocated = allocated
            .into_iter()
            .filter(|line| line.role != ExportLineRole::Coupling);
        for (index, line) in self.lines.iter().enumerate() {
            let role = match line.target_role() {
                Some(LineRole::Drive) => ExportLineRole::Drive,
                Some(LineRole::Readout) => ExportLineRole::Readout,
                None => continue,
            };
            let row = allocated
                .next()
                .ok_or_else(|| invalid("missing allocated detail line"))?;
            if row.role != role || optional_index(row.qudits[0]) != line.qudit {
                return Err(invalid("allocated line does not match the detail line"));
            }
            if role == ExportLineRole::Drive && row.qudits.len() > 1 {
                self.broadcast_lines.insert(index, row.qudits);
            }
        }
        if allocated.next().is_some() {
            return Err(invalid("extra allocated detail line"));
        }
        Ok(self)
    }

    pub(crate) fn select_controller(mut self, bytes: &[u8]) -> Result<Self, Error> {
        let part: DetailPart = serde_json::from_slice(bytes)
            .map_err(|_| Error::InvalidExport("invalid controller detail export"))?;
        self.clock_ghz = part.clock_ghz;
        let all_lines = self.selected_lines.take();
        self.selected_lines = Some(Arc::new(
            part.lines
                .into_iter()
                .map(|line| {
                    let frequency = all_lines
                        .as_ref()
                        .and_then(|frequencies| frequencies.get(&line.line))
                        .copied()
                        .flatten();
                    (line.line, frequency)
                })
                .collect(),
        ));
        let events: BTreeMap<_, _> = part
            .events
            .into_iter()
            .map(|event| (event.index, event))
            .collect();
        let original_pulses = mem::take(&mut self.pulses);
        let mut pulse_indices = vec![None; original_pulses.len()];
        let mut records = Vec::new();
        for record in mem::take(&mut self.records) {
            let index = match &record {
                DetailRecord::Pulse(pulse) => original_pulses[*pulse].index,
                DetailRecord::Wait(wait) => wait.index,
                DetailRecord::ToneChange(change) => change.index,
            };
            let Some(event) = events.get(&index) else {
                continue;
            };
            records.push(match record {
                DetailRecord::Pulse(old_index) => {
                    let mut pulse = original_pulses[old_index].clone();
                    pulse.start_cycles = event.start_cycles;
                    pulse.duration_cycles = event.duration_cycles;
                    pulse.waveform = event.waveform.clone().map(|waveform| {
                        let index = self.waveforms.len();
                        self.waveforms.push(Some(waveform));
                        index
                    });
                    let index = self.pulses.len();
                    pulse_indices[old_index] = Some(index);
                    self.pulses.push(pulse);
                    DetailRecord::Pulse(index)
                }
                DetailRecord::Wait(mut wait) => {
                    wait.start_cycles = event.start_cycles;
                    wait.duration_cycles = event.duration_cycles;
                    DetailRecord::Wait(wait)
                }
                DetailRecord::ToneChange(mut change) => {
                    change.start_cycles = event.start_cycles;
                    DetailRecord::ToneChange(change)
                }
            });
        }
        self.records = records;
        self.acquisitions.retain_mut(|acquisition| {
            let Some(probe) = pulse_indices[acquisition.probe] else {
                return false;
            };
            let event = &events[&self.pulses[probe].index];
            let Some(window) = event
                .acquisitions
                .iter()
                .find(|window| window.index == acquisition.index)
            else {
                return false;
            };
            acquisition.probe = probe;
            acquisition.offset_cycles = window.offset_cycles;
            acquisition.window_cycles = window.window_cycles;
            acquisition.weights = self.waveforms.len();
            self.waveforms.push(Some(window.weights.clone()));
            acquisition.window_start_cycles = window
                .offset_cycles
                .zip(event.start_cycles)
                .and_then(|(offset, start)| start.checked_add(offset));
            true
        });
        Ok(self)
    }
}

#[derive(Deserialize)]
struct DetailPart {
    clock_ghz: f64,
    lines: Vec<DetailPartLine>,
    events: Vec<DetailPartEvent>,
}

#[derive(Deserialize)]
struct DetailPartLine {
    line: usize,
}

#[derive(Deserialize)]
struct DetailPartEvent {
    index: usize,
    start_cycles: Option<i64>,
    duration_cycles: Option<i64>,
    waveform: Option<Waveform>,
    #[serde(default)]
    acquisitions: Vec<DetailPartAcquisition>,
}

#[derive(Deserialize)]
struct DetailPartAcquisition {
    index: i64,
    offset_cycles: Option<i64>,
    window_cycles: Option<i64>,
    weights: Waveform,
}

/// A record in the program's typed controller walk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DetailEvent<'a> {
    /// A drive, readout or probe occurrence.
    Pulse(&'a Pulse),
    /// A wait on a controller line.
    Wait(&'a DetailWait),
    /// An instantaneous change to a tone.
    ToneChange(&'a ToneChange),
}

#[derive(Clone, Debug, PartialEq)]
enum DetailRecord {
    Pulse(usize),
    Wait(DetailWait),
    ToneChange(ToneChange),
}

/// A wait in the scheduled controller walk.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/DetailWait.md")]
pub struct DetailWait {
    /// Original event index in the controller walk.
    #[doc = include_str!("../python_links/DetailWait/index.md")]
    pub index: usize,
    /// Index into [`Detail::lines`], when the wait belongs to a line.
    #[doc = include_str!("../python_links/DetailWait/line.md")]
    pub line: Option<usize>,
    /// Start in program cycles, when known.
    #[doc = include_str!("../python_links/DetailWait/start_cycles.md")]
    pub start_cycles: Option<i64>,
    /// Duration in program cycles, when known.
    #[doc = include_str!("../python_links/DetailWait/duration_cycles.md")]
    pub duration_cycles: Option<i64>,
    /// Iterations of enclosing loops, in outermost-first order.
    #[doc = include_str!("../python_links/DetailWait/iteration.md")]
    pub iteration: Vec<i64>,
    /// Branch arms enclosing this occurrence.
    #[doc = include_str!("../python_links/DetailWait/conditions.md")]
    pub conditions: Vec<DetailCondition>,
}

/// A phase or frequency change in the scheduled controller walk.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/ToneChange.md")]
pub struct ToneChange {
    /// Original event index in the controller walk.
    #[doc = include_str!("../python_links/ToneChange/index.md")]
    pub index: usize,
    /// Index into [`Detail::lines`], when the tone belongs to a line.
    #[doc = include_str!("../python_links/ToneChange/line.md")]
    pub line: Option<usize>,
    /// Start in program cycles, when known.
    #[doc = include_str!("../python_links/ToneChange/start_cycles.md")]
    pub start_cycles: Option<i64>,
    /// Operation such as `"shift_phase"` or `"set_frequency"`.
    #[doc = include_str!("../python_links/ToneChange/change.md")]
    pub change: String,
    /// Index accepted by [`Detail::expression`], when a value is present.
    #[doc = include_str!("../python_links/ToneChange/value.md")]
    pub value: Option<usize>,
    /// Tone frequency after the change in hertz, when known.
    #[doc = include_str!("../python_links/ToneChange/frequency_hz.md")]
    pub frequency_hz: Option<f64>,
    /// Tone phase after the change in radians, when known.
    #[doc = include_str!("../python_links/ToneChange/phase_rad.md")]
    pub phase_rad: Option<f64>,
    /// Iterations of enclosing loops, in outermost-first order.
    #[doc = include_str!("../python_links/ToneChange/iteration.md")]
    pub iteration: Vec<i64>,
    /// Branch arms enclosing this occurrence.
    #[doc = include_str!("../python_links/ToneChange/conditions.md")]
    pub conditions: Vec<DetailCondition>,
}

/// A predicate and selected arm enclosing a detail event.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DetailCondition {
    /// Branch index in the controller walk.
    pub branch: i64,
    /// Whether the event belongs to the positive arm.
    pub arm: bool,
    /// Controller predicate kind.
    pub test: String,
    /// Controller event indices of the readouts used by the test.
    pub readouts: Vec<i64>,
    /// Controller event indices of the classical answers used by the test.
    pub answers: Vec<i64>,
    /// Element of a classical answer selected by a direct answer test.
    pub result: Option<i64>,
    /// Index accepted by [`Detail::expression`] for a computed predicate.
    pub expression: Option<usize>,
    /// Kernel measurement indices for conditions in a program with probes.
    pub measurements: Option<Vec<i64>>,
}

/// A value in the controller walk's shared expression table.
#[derive(Clone, Debug, PartialEq)]
pub enum DetailExpression {
    /// A numeric operand.
    Number(f64),
    /// An explicitly tagged constant.
    Constant(Scalar),
    /// Readout reference. In a predicate it indexes [`DetailCondition::readouts`].
    Readout(i64),
    /// Classical answer reference.
    Answer {
        /// Event index, or an index into [`DetailCondition::answers`] in a predicate.
        event: i64,
        /// Element of the answer.
        result: i64,
    },
    /// A value computed by an operation outside the controller vocabulary.
    Unknown(String),
    /// A controller operation applied to other shared table entries.
    Operation {
        /// Controller operation name.
        name: String,
        /// Declared operand and result type name.
        scalar_type: String,
        /// Indices accepted by [`Detail::expression`].
        operands: Vec<usize>,
    },
}

/// A line in the schedule's controller walk.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DetailLine {
    /// Role of the line in the controller walk.
    pub role: String,
    /// Physical carrier ID, if bound.
    pub qudit: Option<i64>,
    /// Runtime carrier slot index, if the line was allocated from a slot.
    pub slot: Option<i64>,
}

impl DetailLine {
    fn target_role(&self) -> Option<LineRole> {
        match self.role.as_str() {
            "drive" => Some(LineRole::Drive),
            "readout" => Some(LineRole::Readout),
            _ => None,
        }
    }
}

/// The operation that produces a pulse envelope on a control line.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PulseKind {
    /// A waveform on a drive line.
    Drive,
    /// A readout pulse with an associated measurement.
    Readout,
    /// A probe pulse that can anchor separate acquisition windows.
    Probe,
}

/// A pulse occurrence in the schedule, with the tone at its start.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/Pulse.md")]
pub struct Pulse {
    /// Original event index in the controller walk.
    #[doc = include_str!("../python_links/Pulse/index.md")]
    pub index: usize,
    /// The operation that produced the pulse.
    #[doc = include_str!("../python_links/Pulse/kind.md")]
    pub kind: PulseKind,
    /// Index into [`Detail::lines`], when the pulse is associated with a line.
    #[doc = include_str!("../python_links/Pulse/line.md")]
    pub line: Option<usize>,
    /// Physical carrier ID, if bound.
    #[doc = include_str!("../python_links/Pulse/qudit.md")]
    pub qudit: Option<i64>,
    /// Iteration of each enclosing loop, in outermost-first order.
    #[doc = include_str!("../python_links/Pulse/iteration.md")]
    pub iteration: Vec<i64>,
    /// Start of the pulse in program cycles, when known.
    #[doc = include_str!("../python_links/Pulse/start_cycles.md")]
    pub start_cycles: Option<i64>,
    /// Pulse duration in program cycles, when known.
    #[doc = include_str!("../python_links/Pulse/duration_cycles.md")]
    pub duration_cycles: Option<i64>,
    /// Tone frequency at the pulse start in hertz, when known.
    #[doc = include_str!("../python_links/Pulse/frequency_hz.md")]
    pub frequency_hz: Option<f64>,
    /// Tone phase at the pulse start in radians, when known.
    #[doc = include_str!("../python_links/Pulse/phase_rad.md")]
    pub phase_rad: Option<f64>,
    /// Envelope index accepted by [`Detail::waveform`], if one is present.
    pub waveform: Option<usize>,
    /// Branch arms enclosing this occurrence.
    #[doc = include_str!("../python_links/Pulse/conditions.md")]
    pub conditions: Vec<DetailCondition>,
}

impl Pulse {
    /// Resolve the envelope using the detail snapshot that owns this pulse.
    #[doc = include_str!("../python_links/Pulse/waveform.md")]
    pub fn waveform<'a>(&self, detail: &'a Detail) -> Option<&'a Waveform> {
        detail.waveform(self.waveform?)
    }
}

/// An acquisition window anchored to a probe occurrence.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/Acquisition.md")]
pub struct Acquisition {
    /// Index into `Detail::pulses`.
    #[doc = include_str!("../python_links/Acquisition/probe.md")]
    pub probe: usize,
    /// The measurement number in kernel order.
    #[doc = include_str!("../python_links/Acquisition/index.md")]
    pub index: i64,
    /// Window start relative to the probe start, in program cycles.
    #[doc = include_str!("../python_links/Acquisition/offset_cycles.md")]
    pub offset_cycles: Option<i64>,
    /// When the input opens the window, in program cycles. Scheduled details
    /// include the detector return delay where the quantum system specifies one.
    #[doc = include_str!("../python_links/Acquisition/window_start_cycles.md")]
    pub window_start_cycles: Option<i64>,
    /// Acquisition window length in program cycles, when known.
    #[doc = include_str!("../python_links/Acquisition/window_cycles.md")]
    pub window_cycles: Option<i64>,
    /// Detector assigned to the acquired carrier by a single-controller target.
    #[doc = include_str!("../python_links/Acquisition/detector.md")]
    pub detector: Option<i64>,
    /// Index of the integration weights in [`Detail::waveform`].
    #[doc = include_str!("../python_links/Acquisition/weights.md")]
    pub weights: usize,
    /// One row of discriminator coefficients per level, in I, Q, offset order.
    #[doc = include_str!("../python_links/Acquisition/levels.md")]
    pub levels: Vec<[f64; 3]>,
}

const OPERATION: &str = "read module detail";

pub(crate) struct NumberedReadout {
    pub qudit: i64,
    pub start: i64,
    pub iteration: Vec<i64>,
    pub operation: i64,
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: OPERATION,
        reason,
    }
}

fn optional_index(value: i64) -> Option<i64> {
    (value >= 0).then_some(value)
}

fn copy_lines(
    lines: &[sys::cqp_detail_line],
    strings: &TableStrings<'_>,
) -> Result<Vec<DetailLine>, Error> {
    lines
        .iter()
        .map(|line| {
            Ok(DetailLine {
                role: strings.get(line.role)?.to_owned(),
                qudit: optional_index(line.qudit),
                slot: optional_index(line.slot),
            })
        })
        .collect()
}

fn section<T>(column: &[T], range: sys::cqp_walk_range) -> Result<&[T], Error> {
    let end = range
        .begin
        .checked_add(range.count)
        .ok_or_else(|| invalid("detail range overflows"))?;
    column
        .get(range.begin..end)
        .ok_or_else(|| invalid("detail range outside its column"))
}

fn expression_index(index: i32, count: usize) -> Result<Option<usize>, Error> {
    match index {
        -1 => Ok(None),
        index if (0..count).contains(&(index as usize)) => Ok(Some(index as usize)),
        _ => Err(invalid("expression index outside the detail table")),
    }
}

fn copy_expression(
    raw: &sys::cqp_detail_expression,
    strings: &TableStrings<'_>,
    indices: &[i32],
    count: usize,
) -> Result<DetailExpression, Error> {
    Ok(match u32::from(raw.kind) {
        sys::CQP_EXPRESSION_NUMBER => DetailExpression::Number(raw.number),
        sys::CQP_EXPRESSION_CONSTANT => {
            let value = match strings.get(raw.type_)? {
                "bool" => Scalar::Bool(raw.number != 0.0),
                "int"
                    if (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0)
                        .contains(&raw.number) =>
                {
                    Scalar::Int(raw.number as i64)
                }
                _ => Scalar::Float(raw.number),
            };
            DetailExpression::Constant(value)
        }
        sys::CQP_EXPRESSION_READOUT => DetailExpression::Readout(raw.event),
        sys::CQP_EXPRESSION_ANSWER => DetailExpression::Answer {
            event: raw.event,
            result: raw.result,
        },
        sys::CQP_EXPRESSION_UNKNOWN => DetailExpression::Unknown(strings.get(raw.name)?.to_owned()),
        sys::CQP_EXPRESSION_OPERATION => DetailExpression::Operation {
            name: strings.get(raw.operation)?.to_owned(),
            scalar_type: strings.get(raw.type_)?.to_owned(),
            operands: section(indices, raw.operands)?
                .iter()
                .map(|&index| {
                    expression_index(index, count)?
                        .ok_or_else(|| invalid("missing detail expression operand"))
                })
                .collect::<Result<_, _>>()?,
        },
        _ => return Err(invalid("unknown detail expression kind")),
    })
}

fn copy_condition(
    raw: &sys::cqp_detail_condition,
    strings: &TableStrings<'_>,
    integers: &[i64],
    expression_count: usize,
) -> Result<DetailCondition, Error> {
    Ok(DetailCondition {
        branch: raw.branch,
        arm: raw.arm != 0,
        test: strings.get(raw.test)?.to_owned(),
        readouts: section(integers, raw.readouts)?.to_vec(),
        answers: section(integers, raw.answers)?.to_vec(),
        result: optional_index(raw.answer_result),
        expression: expression_index(raw.expression, expression_count)?,
        measurements: (raw.measurements.begin != usize::MAX)
            .then(|| section(integers, raw.measurements).map(<[i64]>::to_vec))
            .transpose()?,
    })
}

fn waveform_parameter_names(shape: &str) -> &[&str] {
    match shape {
        "square" => &["duration", "amplitude", "amplitude_imag"],
        "gaussian" | "tanh_ramp" => &["duration", "amplitude", "sigma"],
        "drag" => &["duration", "amplitude", "sigma", "beta"],
        "cosine" => &["duration", "amplitude"],
        "gaussian_square" => &["duration", "amplitude", "sigma", "risefall"],
        "custom" => &["duration"],
        "scale" => &["factor"],
        _ => &[],
    }
}

fn waveform_tree(
    nodes: &[sys::cqp_waveform_node],
    strings: &TableStrings<'_>,
    integers: &[i64],
    numbers: &[f64],
) -> Result<Option<Waveform>, Error> {
    let mut built: Vec<Option<Waveform>> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let operation = strings.get(node.operation)?;
        let (shape, name) = operation.split_once(':').unwrap_or((operation, ""));
        let coefficients = section(numbers, node.numbers)?;
        let operands = section(integers, node.children)?;
        let children = operands
            .iter()
            .map(|&index| {
                usize::try_from(index)
                    .ok()
                    .and_then(|index| built.get_mut(index))
                    .and_then(Option::take)
                    .ok_or_else(|| invalid("invalid postorder waveform child"))
            })
            .collect::<Result<_, _>>()?;
        let mut waveform = Waveform {
            shape: shape.to_owned(),
            name: (!name.is_empty()).then(|| name.to_owned()),
            params: None,
            of: children,
            samples: Vec::new(),
            values: Vec::new(),
            id: None,
            shape_id: None,
        };
        let names = waveform_parameter_names(shape);
        let literals = coefficients
            .iter()
            .map(|&value| (!value.is_nan()).then_some(Expression::Scalar(Scalar::Float(value))));
        if shape == "custom_samples" {
            waveform.samples = coefficients.to_vec();
        } else if !names.is_empty() && names.len() == coefficients.len() {
            waveform.params = Some(
                names
                    .iter()
                    .map(|&name| name.to_owned())
                    .zip(literals)
                    .collect(),
            );
        } else {
            waveform.values = literals.collect();
        }
        built.push(Some(waveform));
    }
    let root = built.pop().flatten();
    if built.iter().any(Option::is_some) {
        return Err(invalid("unused nodes in a waveform tree"));
    }
    Ok(root)
}

fn waveform_index(index: usize, count: usize) -> Result<Option<usize>, Error> {
    match index {
        usize::MAX => Ok(None),
        index if index < count => Ok(Some(index)),
        _ => Err(invalid("waveform index outside the detail table")),
    }
}

fn acquisition(
    raw: &sys::cqp_detail_acquisition,
    numbers: &[f64],
    waveform_count: usize,
    probe: usize,
    start: Option<i64>,
) -> Result<Acquisition, Error> {
    let offset = (raw.present & 1 != 0).then_some(raw.offset);
    let window_start = start
        .zip(offset)
        .map(|(start, offset)| {
            start
                .checked_add(offset)
                .ok_or_else(|| invalid("acquisition window start overflows"))
        })
        .transpose()?;
    let (levels, remainder) = section(numbers, raw.levels)?.as_chunks::<3>();
    if !remainder.is_empty() {
        return Err(invalid("incomplete discriminator coefficients"));
    }
    Ok(Acquisition {
        probe,
        index: raw.measurement,
        offset_cycles: offset,
        window_start_cycles: window_start,
        window_cycles: (raw.present & 2 != 0).then_some(raw.duration),
        detector: None,
        weights: waveform_index(raw.weights, waveform_count)?
            .ok_or_else(|| invalid("acquisition is missing weights"))?,
        levels: levels.to_vec(),
    })
}

impl Module {
    /// Read pulse, wait, tone change and acquisition records in the controller walk.
    pub fn detail(&self) -> Result<Detail, Error> {
        self.detail_with_flags(0)
    }

    pub(crate) fn summary_detail(
        &self,
        rolled_loops: bool,
        segments: bool,
    ) -> Result<Detail, Error> {
        let mut flags = 0;
        if rolled_loops {
            flags |= sys::CQP_DETAIL_ROLLED_LOOPS;
        }
        if segments {
            flags |= sys::CQP_DETAIL_SEGMENTS;
        }
        self.detail_with_flags(flags)
    }

    fn detail_with_flags(&self, flags: u32) -> Result<Detail, Error> {
        let (raw, storage) = self.native_detail(flags)?;
        copy_detail(&raw, &storage, flags)
    }

    pub(crate) fn bounded_timing_replay(&self) -> Result<(Detail, Vec<Segment>), Error> {
        let (raw, storage) = self.native_detail(sys::CQP_DETAIL_BOUNDED_REPLAY)?;
        // SAFETY: Both views are initialized in the successful replay's buffer.
        let (strings, rows) = unsafe {
            (
                storage.table_strings(raw.strings, OPERATION)?,
                storage.column(
                    raw.segment_boundaries,
                    raw.segment_boundary_count,
                    OPERATION,
                )?,
            )
        };
        let segments = super::timing::copy_segments(&strings, rows)?;
        let detail = copy_detail(&raw, &storage, sys::CQP_DETAIL_BOUNDED_REPLAY)?;
        Ok((detail, segments))
    }

    fn native_detail(&self, flags: u32) -> Result<(sys::cqp_detail_table, Buffer), Error> {
        // SAFETY: Every field has a valid zero value. The ABI receives the output size.
        let mut raw: sys::cqp_detail_table = unsafe { mem::zeroed() };
        raw.size = mem::size_of::<sys::cqp_detail_table>();
        // SAFETY: The module is live and raw is a writable, sized output record.
        let status = unsafe { sys::cqp_module_detail(self.raw.as_ptr(), flags, &mut raw) };
        let storage = Buffer(raw.storage);
        check_status(status)?;
        Ok((raw, storage))
    }

    pub(crate) fn controller_detail_part(&self, controller: usize) -> Result<Buffer, Error> {
        let selector = controller_selector(Some(controller))?;
        let mut storage = Buffer(sys::cqp_buffer {
            data: std::ptr::null_mut(),
            size: 0,
        });
        // SAFETY: The module is live and storage is a writable output buffer.
        let status = unsafe {
            sys::cqp_module_controller_detail(self.raw.as_ptr(), selector, &mut storage.0)
        };
        check_status(status)?;
        Ok(storage)
    }

    pub(crate) fn numbered_readouts(
        &self,
        rolled_loops: bool,
    ) -> Result<Vec<NumberedReadout>, Error> {
        // SAFETY: A zeroed table with its size initialized is a valid ABI output slot.
        let mut raw: sys::cqp_detail_table = unsafe { mem::zeroed() };
        raw.size = mem::size_of::<sys::cqp_detail_table>();
        let flags = if rolled_loops {
            sys::CQP_DETAIL_ROLLED_LOOPS
        } else {
            0
        };
        // SAFETY: The module is live and the table is writable for the duration of the call.
        let status = unsafe { sys::cqp_module_detail(self.raw.as_ptr(), flags, &mut raw) };
        let storage = Buffer(raw.storage);
        check_status(status)?;
        // SAFETY: The successful native call returns these columns in storage.
        let (strings, kinds, ids, qudits, starts, present, iterations, integers) = unsafe {
            (
                storage.table_strings(raw.strings, OPERATION)?,
                storage.column(raw.kinds, raw.count, OPERATION)?,
                storage.column(raw.operation_ids, raw.count, OPERATION)?,
                storage.column(raw.qudits, raw.count, OPERATION)?,
                storage.column(raw.starts, raw.count, OPERATION)?,
                storage.column(raw.present, raw.count, OPERATION)?,
                storage.column(raw.iterations, raw.count, OPERATION)?,
                storage.column(raw.integers.data, raw.integers.count, OPERATION)?,
            )
        };
        let mut readouts = Vec::new();
        for index in 0..raw.count {
            if ids[index] >= 0
                && qudits[index] >= 0
                && present[index] & 1 != 0
                && strings.get(kinds[index])? == "readout"
            {
                readouts.push(NumberedReadout {
                    qudit: qudits[index],
                    start: starts[index],
                    iteration: section(integers, iterations[index])?.to_vec(),
                    operation: ids[index],
                });
            }
        }
        Ok(readouts)
    }
}

fn copy_detail(raw: &sys::cqp_detail_table, storage: &Buffer, flags: u32) -> Result<Detail, Error> {
    let segments = flags & (sys::CQP_DETAIL_SEGMENTS | sys::CQP_DETAIL_BOUNDED_REPLAY) != 0;
    let has_waveforms = flags & sys::CQP_DETAIL_BOUNDED_REPLAY == 0;
    let event_segments = if segments {
        // SAFETY: The native detail puts one segment number per event in storage.
        unsafe { storage.column(raw.segments, raw.count, OPERATION)? }.to_vec()
    } else {
        Vec::new()
    };
    // SAFETY: A successful native call supplies typed columns in this live buffer.
    let (strings, lines, waveform_ranges, nodes, acquisitions, integers, numbers) = unsafe {
        (
            storage.table_strings(raw.strings, OPERATION)?,
            storage.column(raw.lines, raw.line_count, OPERATION)?,
            storage.column(raw.waveforms, raw.waveform_count, OPERATION)?,
            storage.column(raw.waveform_nodes, raw.waveform_node_count, OPERATION)?,
            storage.column(raw.acquisitions, raw.acquisition_count, OPERATION)?,
            storage.column(raw.integers.data, raw.integers.count, OPERATION)?,
            storage.column(raw.numbers.data, raw.numbers.count, OPERATION)?,
        )
    };
    let lines = copy_lines(lines, &strings)?;
    let waveforms = waveform_ranges
        .iter()
        .map(|&range| waveform_tree(section(nodes, range)?, &strings, integers, numbers))
        .collect::<Result<Vec<_>, Error>>()?;
    // SAFETY: The native ABI places the condition and expression tables in this buffer.
    let (condition_rows, expression_rows, expression_indices) = unsafe {
        (
            storage.column(raw.condition_rows, raw.condition_count, OPERATION)?,
            storage.column(raw.expressions, raw.expression_count, OPERATION)?,
            storage.column(
                raw.expression_indices,
                raw.expression_index_count,
                OPERATION,
            )?,
        )
    };
    let expressions = expression_rows
        .iter()
        .enumerate()
        // Operands precede their parent in the table.
        .map(|(index, row)| copy_expression(row, &strings, expression_indices, index))
        .collect::<Result<Vec<_>, Error>>()?;
    // SAFETY: These columns are owned by the same successful native detail call.
    let (runtime_indices, runtime_values, runtime_operands) = unsafe {
        (
            storage.column(raw.runtime_indices, raw.count, OPERATION)?,
            storage.column(raw.runtime_values, raw.runtime_value_count, OPERATION)?,
            storage.column(raw.waveform_operands, raw.waveform_operand_count, OPERATION)?,
        )
    };

    // SAFETY: Every event column has raw.count entries in the same buffer.
    let (
        kinds,
        event_lines,
        qudits,
        starts,
        durations,
        present,
        envelopes,
        iterations,
        frequencies,
        phases,
        windows,
        event_conditions,
        tone_state_changes,
        tone_state_values,
    ) = unsafe {
        (
            storage.column(raw.kinds, raw.count, OPERATION)?,
            storage.column(raw.event_lines, raw.count, OPERATION)?,
            storage.column(raw.qudits, raw.count, OPERATION)?,
            storage.column(raw.starts, raw.count, OPERATION)?,
            storage.column(raw.durations, raw.count, OPERATION)?,
            storage.column(raw.present, raw.count, OPERATION)?,
            storage.column(raw.waveform_indices, raw.count, OPERATION)?,
            storage.column(raw.iterations, raw.count, OPERATION)?,
            storage.column(raw.frequencies_hz, raw.count, OPERATION)?,
            storage.column(raw.phases, raw.count, OPERATION)?,
            storage.column(raw.acquisitions_by_event, raw.count, OPERATION)?,
            storage.column(raw.conditions, raw.count, OPERATION)?,
            storage.column(raw.tone_state_changes, raw.count, OPERATION)?,
            storage.column(raw.tone_state_values, raw.count, OPERATION)?,
        )
    };
    let mut pulses = Vec::new();
    let mut found = Vec::new();
    let mut records = Vec::new();
    let mut waveform_operands = BTreeMap::new();
    for index in 0..raw.count {
        let event_type = strings.get(kinds[index])?;
        let kind = match event_type {
            "drive" => Some(PulseKind::Drive),
            "readout" => Some(PulseKind::Readout),
            "probe" => Some(PulseKind::Probe),
            "wait" | "frame_update" => None,
            _ => continue,
        };
        let line = usize::try_from(event_lines[index]).ok();
        if line.is_some_and(|line| line >= lines.len()) {
            return Err(invalid("event line outside the detail table"));
        }
        let start = (present[index] & 1 != 0).then_some(starts[index]);
        let duration = (present[index] & 2 != 0).then_some(durations[index]);
        let iteration = section(integers, iterations[index])?.to_vec();
        let frequency_hz = frequencies[index].is_finite().then_some(frequencies[index]);
        let phase_rad = phases[index].is_finite().then_some(phases[index]);
        let conditions = section(condition_rows, event_conditions[index])?
            .iter()
            .map(|row| copy_condition(row, &strings, integers, expressions.len()))
            .collect::<Result<Vec<_>, Error>>()?;
        let Some(kind) = kind else {
            let record = if event_type == "wait" {
                DetailRecord::Wait(DetailWait {
                    index,
                    line,
                    start_cycles: start,
                    duration_cycles: duration,
                    iteration,
                    conditions,
                })
            } else {
                DetailRecord::ToneChange(ToneChange {
                    index,
                    line,
                    start_cycles: start,
                    change: strings.get(tone_state_changes[index])?.to_owned(),
                    value: expression_index(tone_state_values[index], expressions.len())?,
                    frequency_hz,
                    phase_rad,
                    iteration,
                    conditions,
                })
            };
            records.push(record);
            continue;
        };
        let waveform = waveform_index(envelopes[index], waveforms.len())?;
        if let Some(runtime) = expression_index(runtime_indices[index], runtime_values.len())?
            && has_waveforms
        {
            let operands = section(runtime_operands, runtime_values[runtime].waveform)?;
            if !operands.is_empty() {
                let waveform =
                    waveform.ok_or_else(|| invalid("runtime operands need a waveform"))?;
                let waveform_nodes = section(nodes, waveform_ranges[waveform])?;
                let mut operands = operands
                    .iter()
                    .map(|operand| {
                        let node = usize::try_from(operand.node)
                            .ok()
                            .filter(|&node| node < waveform_nodes.len())
                            .ok_or_else(|| invalid("runtime waveform node outside its tree"))?;
                        let parameter = usize::try_from(operand.operand)
                            .ok()
                            .filter(|&parameter| parameter < waveform_nodes[node].numbers.count)
                            .ok_or_else(|| {
                                invalid("runtime waveform parameter outside its node")
                            })?;
                        let expression =
                            expression_index(operand.expression, expressions.len())?
                                .ok_or_else(|| invalid("missing runtime waveform expression"))?;
                        Ok(RuntimeWaveformOperand {
                            node,
                            parameter,
                            expression,
                        })
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                operands.sort_by_key(|operand| (operand.node, operand.parameter));
                waveform_operands.insert(index, operands);
            }
        }
        for window in section(acquisitions, windows[index])? {
            found.push(acquisition(
                window,
                numbers,
                waveforms.len(),
                pulses.len(),
                start,
            )?);
        }
        records.push(DetailRecord::Pulse(pulses.len()));
        pulses.push(Pulse {
            index,
            kind,
            line,
            qudit: optional_index(qudits[index]),
            iteration,
            start_cycles: start,
            duration_cycles: duration,
            frequency_hz,
            phase_rad,
            waveform,
            conditions,
        });
    }
    Ok(Detail {
        selected_lines: None,
        fine_delays: None,
        clock_ghz: raw.clock_ghz,
        lines,
        pulses,
        acquisitions: found,
        waveforms,
        records,
        expressions,
        waveform_operands,
        event_segments,
        broadcast_lines: BTreeMap::new(),
    })
}
