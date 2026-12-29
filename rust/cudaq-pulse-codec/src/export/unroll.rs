// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    f64::consts::{PI, TAU},
    fmt,
};

use serde::{Deserialize, Deserializer, de};
use serde_json::{Value, json};

use super::{Condition, ControllerLine, EventKind, Tone};
use crate::backends::{FORMAT, STRUCTURED_FORMAT};
use cudaq_pulse_electronics::timing::controller_ratio;

mod lines;
mod waveforms;
use lines::FlatLines;
use waveforms::FlatWaveform;

/// A controller document could not be expanded into a flat program.
#[derive(Debug)]
#[non_exhaustive]
pub enum UnrollError {
    /// Required input data was missing or inconsistent.
    Invalid(&'static str),
    /// This kind of structured program is outside the standalone converter's scope.
    Unsupported(&'static str),
    /// A controller document field could not be decoded.
    Decode(serde_json::Error),
    /// Expansion would exceed the requested number of output events.
    EventLimit(usize),
}

impl fmt::Display for UnrollError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(what) => write!(f, "cannot unroll: {what}"),
            Self::Unsupported(what) => write!(f, "standalone unrolling does not support {what}"),
            Self::Decode(error) => {
                write!(f, "cannot unroll an invalid controller program: {error}")
            }
            Self::EventLimit(limit) => write!(f, "unrolling needs more than {limit} output events"),
        }
    }
}

impl std::error::Error for UnrollError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(error) => Some(error),
            _ => None,
        }
    }
}

/// Expand a concrete /2 program with fixed-period loops on drive and readout lines.
/// Event times and loop periods can include fractional cycles.
/// Shared lines expand into separate flat handles for the carriers used by the
/// program. Sample tables use whole samples per program cycle.
/// Measurement and classical answer references are renumbered for each
/// iteration in branches, waveforms, and frame changes. Variable waits keep
/// their segment placement and phase steps are applied in program order.
/// Only the concrete event tree is expanded. Embedded definitions and bindings
/// are omitted from the flat result, which retains symbolic provenance.
///
/// `max_events` bounds expansion. A /1 input is returned as a copy.
#[doc = include_str!("../python_links/export/unroll.md")]
pub fn unroll(program: &Value, max_events: usize) -> Result<Value, UnrollError> {
    match program["format"].as_str() {
        Some(FORMAT) => return Ok(program.clone()),
        Some(STRUCTURED_FORMAT) => {}
        _ => {
            return Err(UnrollError::Invalid(
                "expected a controller /1 or /2 program",
            ));
        }
    }
    let source = program
        .as_object()
        .ok_or(UnrollError::Invalid("expected a controller document"))?;
    let decoded = Program::deserialize(program).map_err(UnrollError::Decode)?;
    let lines = FlatLines::new(&decoded, program)?;
    let sample_rate = if source.contains_key("samples") {
        source
            .get("sample_rate_ghz")
            .cloned()
            .ok_or(UnrollError::Invalid("missing sample rate"))?
    } else {
        Value::Null
    };
    if !sample_rate.is_null() {
        let rate = sample_rate
            .as_f64()
            .ok_or(UnrollError::Invalid("invalid sample rate"))?;
        let clock = program["clock_ghz"]
            .as_f64()
            .ok_or(UnrollError::Invalid("invalid program clock"))?;
        if !matches!(controller_ratio(rate, clock), Some([_, 1])) {
            return Err(UnrollError::Invalid(
                "format /1 samples at a whole multiple of the program clock",
            ));
        }
    }
    let samples = program
        .get("samples")
        .filter(|samples| !samples.is_null())
        .map(array)
        .transpose()?;
    let raw_waveforms = array(&program["waveforms"])?;
    if samples.is_some_and(|samples| samples.len() != raw_waveforms.len()) {
        return Err(UnrollError::Invalid(
            "sample table does not match the waveform table",
        ));
    }
    let mut next_id = 0;
    let nodes = number(&decoded.events, array(&program["events"])?, &mut next_id)?;
    let count = count_events(&nodes);
    if count > max_events {
        return Err(UnrollError::EventLimit(max_events));
    }
    let waveforms = raw_waveforms
        .iter()
        .enumerate()
        .map(|(index, waveform)| {
            FlatWaveform::new(
                waveform,
                samples
                    .map(|table| &table[index])
                    .filter(|sample| !sample.is_null()),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut state = Expansion {
        waveforms,
        lines,
        stack: Vec::new(),
        latest: vec![None; next_id],
        segment_count: program["segments"].as_array().map(|rows| rows.len().max(1)),
        branches: BTreeMap::new(),
        events: Vec::new(),
    };
    state
        .events
        .try_reserve_exact(count)
        .map_err(|_| UnrollError::EventLimit(max_events))?;
    state.expand(&nodes, Shift::Whole(0))?;

    let mut flat: serde_json::Map<String, Value> = source
        .iter()
        .filter(|(key, _)| {
            !matches!(
                key.as_str(),
                "controller"
                    | "programs"
                    | "bindings"
                    | "waveforms"
                    | "samples"
                    | "sample_rate_ghz"
                    | "parameters"
                    | "lines"
                    | "events"
            )
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let mut controller = source
        .get("controller")
        .cloned()
        .ok_or(UnrollError::Invalid("missing controller"))?;
    if let Some(limits) = controller.as_object_mut()
        && limits.get("processors").is_some_and(|processors| {
            processors.is_null() || processors.as_array().is_some_and(Vec::is_empty)
        })
    {
        limits.remove("processors");
    }
    let links = flat
        .get_mut("links")
        .and_then(Value::as_object_mut)
        .ok_or(UnrollError::Invalid("missing links"))?;
    for link in links.values_mut() {
        let fields = link
            .as_object_mut()
            .ok_or(UnrollError::Invalid("invalid link record"))?;
        for (structured, flat) in [
            ("send_ns", "fixed_ns"),
            ("bandwidth_bytes_per_ns", "bytes_per_ns"),
            ("answer_delay_ns", "feedback_ns"),
        ] {
            if let Some(value) = fields.remove(structured) {
                fields.insert(flat.into(), value);
            }
        }
    }
    if let Some(frames) = source.get("frame_state") {
        let mut frames = state.final_frames(frames)?;
        if state.lines.shared {
            state.lines.remap_frames(&mut frames)?;
        }
        flat.insert("frame_state".into(), frames);
    }
    if state.lines.shared {
        if let Some(tones) = flat.get_mut("runtime_tones") {
            state.lines.remap_frames(tones)?;
        }
        flat.insert(
            "segments".into(),
            state.lines.segments(&program["segments"], &state.events)?,
        );
    }
    flat.insert("format".into(), json!(FORMAT));
    flat.insert("limits".into(), controller);
    if source.contains_key("schedule") {
        flat.insert("sample_rate_ghz".into(), sample_rate);
    }
    flat.insert("lines".into(), Value::Array(state.lines.rows));
    flat.insert("events".into(), Value::Array(state.events));
    Ok(Value::Object(flat))
}

fn array(value: &Value) -> Result<&[Value], UnrollError> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or(UnrollError::Invalid("expected an array"))
}

// Decode only the fields the standalone converter uses. The rest of the
// controller document is forwarded or dropped according to the flat format.
#[derive(Deserialize)]
struct Program {
    lines: Vec<ControllerLine>,
    events: Vec<Event>,
}

#[derive(Deserialize)]
struct Event {
    kind: EventKind,
    line: Option<usize>,
    tone_slot: Option<usize>,
    #[serde(default)]
    lines: Vec<usize>,
    #[serde(default)]
    qudits: Vec<i64>,
    start_cycles: Option<Cycle>,
    duration_cycles: Option<Cycle>,
    segment: Option<usize>,
    period_cycles: Option<Cycle>,
    trips: Option<i64>,
    waveform: Option<usize>,
    function: Option<String>,
    link: Option<i64>,
    wait: Option<String>,
    #[serde(default)]
    iteration: Vec<Option<i64>>,
    #[serde(default)]
    body: Vec<Self>,
    #[serde(default)]
    tones: Vec<Tone>,
    #[serde(default)]
    conditions: Vec<Condition>,
}

struct Node<'a> {
    id: usize,
    event: &'a Event,
    wire: &'a Value,
    body: Vec<Self>,
    count: usize,
    trips: usize,
}

fn number<'a>(
    decoded: &'a [Event],
    wire: &'a [Value],
    next_id: &mut usize,
) -> Result<Vec<Node<'a>>, UnrollError> {
    if decoded.len() != wire.len() {
        return Err(UnrollError::Invalid(
            "decoded event count differs from its document",
        ));
    }
    decoded
        .iter()
        .zip(wire)
        .map(|(event, wire)| {
            let id = *next_id;
            *next_id += 1;
            let (body, count, trips) = if event.kind == EventKind::Loop {
                let trips = event
                    .trips
                    .and_then(|trips| usize::try_from(trips).ok())
                    .ok_or(UnrollError::Invalid(
                        "expected a nonnegative loop trip count",
                    ))?;
                let body = number(&event.body, array(&wire["body"])?, next_id)?;
                let count = count_events(&body).saturating_mul(trips);
                (body, count, trips)
            } else {
                (Vec::new(), 1, 0)
            };
            Ok(Node {
                id,
                event,
                wire,
                body,
                count,
                trips,
            })
        })
        .collect()
}

fn count_events(nodes: &[Node<'_>]) -> usize {
    nodes
        .iter()
        .map(|node| node.count)
        .fold(0, usize::saturating_add)
}

struct Round<'a> {
    depth: usize,
    iteration: i64,
    offset: usize,
    conditions: &'a [Condition],
}

#[derive(Clone, Copy)]
enum Cycle {
    Whole(i64),
    Fractional(f64),
}

impl<'de> Deserialize<'de> for Cycle {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let number = serde_json::Number::deserialize(deserializer)?;
        if let Some(whole) = number.as_i64() {
            Ok(Self::Whole(whole))
        } else if number.is_f64()
            && let Some(fractional) = number.as_f64().filter(|value| value.is_finite())
        {
            Ok(Self::Fractional(fractional))
        } else {
            Err(de::Error::custom(
                "cycle coordinate is outside the supported range",
            ))
        }
    }
}

impl Cycle {
    fn add(self, cycles: Self) -> Result<Self, UnrollError> {
        match (self, cycles) {
            (Self::Whole(start), Self::Whole(cycles)) => start
                .checked_add(cycles)
                .map(Self::Whole)
                .ok_or_else(invalid_time),
            (start, cycles) => Ok(Self::Fractional(start.as_f64() + cycles.as_f64())),
        }
    }

    fn as_f64(self) -> f64 {
        match self {
            Self::Whole(cycles) => cycles as f64,
            Self::Fractional(cycles) => cycles,
        }
    }

    fn json(self) -> Result<Value, UnrollError> {
        let number = match self {
            Self::Whole(cycles) => cycles.into(),
            Self::Fractional(cycles) => {
                serde_json::Number::from_f64(cycles).ok_or_else(invalid_time)?
            }
        };
        Ok(Value::Number(number))
    }
}

#[derive(Clone, Copy)]
enum Shift {
    Whole(i64),
    Fractional { high: f64, low: f64 },
}

impl Shift {
    fn advance(self, period: Cycle, offset: i64) -> Result<Self, UnrollError> {
        let increment = match period {
            Cycle::Whole(period) => {
                let cycles = period.checked_mul(offset).ok_or_else(invalid_time)?;
                if let Self::Whole(start) = self {
                    return start
                        .checked_add(cycles)
                        .map(Self::Whole)
                        .ok_or_else(invalid_time);
                }
                cycles as f64
            }
            Cycle::Fractional(period) => period * offset as f64,
        };
        let (high, low) = match self {
            Self::Whole(start) => (start as f64, 0.0),
            Self::Fractional { high, low } => (high, low),
        };
        let total = high + increment;
        // Accumulate each loop's offset with the same compensation as Python's sum.
        let residual = if high.abs() >= increment.abs() {
            (high - total) + increment
        } else {
            (increment - total) + high
        };
        Ok(Self::Fractional {
            high: total,
            low: low + residual,
        })
    }

    fn place(self, start: Cycle) -> Result<Cycle, UnrollError> {
        match self {
            Self::Whole(shift) => start.add(Cycle::Whole(shift)),
            Self::Fractional { high, low } => start.add(Cycle::Fractional(high + low)),
        }
    }
}

struct Expansion<'a> {
    waveforms: Vec<FlatWaveform<'a>>,
    lines: FlatLines,
    stack: Vec<Round<'a>>,
    latest: Vec<Option<(EventKind, usize)>>,
    segment_count: Option<usize>,
    branches: BTreeMap<(usize, Vec<usize>), usize>,
    events: Vec<Value>,
}

impl<'a> Expansion<'a> {
    fn expand(&mut self, nodes: &[Node<'a>], shift: Shift) -> Result<(), UnrollError> {
        for node in nodes.iter().filter(|node| node.count != 0) {
            if node.event.kind == EventKind::Loop {
                let period = node
                    .event
                    .period_cycles
                    .ok_or(UnrollError::Unsupported("loops without a fixed period"))?;
                let first = node
                    .wire
                    .get("first_iteration")
                    .map_or(Some(0), Value::as_i64)
                    .ok_or(UnrollError::Invalid("invalid first loop iteration"))?;
                for offset in 0..node.trips {
                    let count = i64::try_from(offset).map_err(|_| invalid_time())?;
                    let at = shift.advance(period, count)?;
                    let iteration = first.checked_add(count).ok_or_else(invalid_time)?;
                    self.stack.push(Round {
                        depth: node.event.iteration.len(),
                        iteration,
                        offset,
                        conditions: &node.event.conditions,
                    });
                    self.expand(&node.body, at)?;
                    self.stack.pop();
                }
            } else {
                self.event(node, shift)?;
            }
        }
        Ok(())
    }

    fn conditions(
        &mut self,
        conditions: &[Condition],
        wire: &Value,
    ) -> Result<Vec<Value>, UnrollError> {
        conditions
            .iter()
            .zip(wire.as_array().into_iter().flatten())
            .map(|(condition, raw)| {
                let readouts = condition
                    .readouts
                    .iter()
                    .map(|&id| self.reference(id, EventKind::Readout))
                    .collect::<Result<Vec<_>, _>>()?;
                let answers = condition
                    .answers
                    .iter()
                    .map(|&id| self.reference(id, EventKind::Answer))
                    .collect::<Result<Vec<_>, _>>()?;
                let rounds = self
                    .stack
                    .iter()
                    .filter(|round| {
                        !round
                            .conditions
                            .iter()
                            .any(|outer| outer.branch == condition.branch)
                    })
                    .map(|round| round.offset)
                    .collect::<Vec<_>>();
                let next = self.branches.len();
                let branch = *self
                    .branches
                    .entry((condition.branch, rounds))
                    .or_insert(next);
                let mut flat = json!({
                    "branch": branch, "arm": condition.arm, "readouts": readouts,
                    "answers": answers, "test": condition.test,
                });
                if let Some(result) = raw.get("result") {
                    flat["result"] = result.clone();
                }
                if let Some(expression) = raw.get("expression") {
                    flat["expression"] = self.expression(expression)?;
                }
                Ok(flat)
            })
            .collect()
    }

    fn frame_updates(&mut self, wire: &Value, shift: Shift) -> Result<Value, UnrollError> {
        let updates = array(wire)?
            .iter()
            .map(|update| {
                let raw_conditions = &update["conditions"];
                let conditions = if raw_conditions.is_null() {
                    Vec::new()
                } else {
                    Vec::<Condition>::deserialize(raw_conditions).map_err(UnrollError::Decode)?
                };
                let start = Option::<Cycle>::deserialize(&update["start_cycles"])
                    .map_err(UnrollError::Decode)?
                    .map(|start| shift.place(start)?.json())
                    .transpose()?;
                let mut flat = json!({
                    "id": update["id"], "op": update["op"], "start_cycles": start,
                    "value": self.expression(&update["value"])?,
                    "conditions": self.conditions(&conditions, raw_conditions)?,
                });
                if let Some(tone) = update.get("tone") {
                    flat["tone"] = tone.clone();
                }
                Ok(flat)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Value::Array(updates))
    }

    fn final_frames(&mut self, wire: &Value) -> Result<Value, UnrollError> {
        let frames = array(wire)?
            .iter()
            .map(|entry| {
                let mut frame = entry.clone();
                if let Some(updates) = entry.get("frame_updates") {
                    frame["frame_updates"] = self.frame_updates(updates, Shift::Whole(0))?;
                }
                Ok(frame)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Value::Array(frames))
    }

    fn reference(&self, id: usize, kind: EventKind) -> Result<usize, UnrollError> {
        self.latest
            .get(id)
            .copied()
            .flatten()
            .filter(|&(found, _)| found == kind)
            .map(|(_, index)| index)
            .ok_or(UnrollError::Invalid(if kind == EventKind::Readout {
                "branch references an unavailable readout"
            } else {
                "expression or branch references an unavailable classical answer"
            }))
    }

    fn expression(&self, raw: &Value) -> Result<Value, UnrollError> {
        if let Some(readout) = raw.get("readout") {
            return Ok(json!({"readout": self.reference(event_id(readout)?, EventKind::Readout)?}));
        }
        if let Some(answer) = raw.get("answer") {
            return Ok(json!({
                "answer": self.reference(event_id(answer)?, EventKind::Answer)?,
                "result": raw["result"],
            }));
        }
        let Some(fields) = raw.as_object() else {
            return Ok(raw.clone());
        };
        let mapped = fields
            .iter()
            .map(|(key, value)| {
                let value = if matches!(key.as_str(), "of" | "terms") {
                    Value::Array(
                        array(value)?
                            .iter()
                            .map(|child| self.expression(child))
                            .collect::<Result<Vec<_>, _>>()?,
                    )
                } else {
                    value.clone()
                };
                Ok((key.clone(), value))
            })
            .collect::<Result<serde_json::Map<_, _>, UnrollError>>()?;
        Ok(Value::Object(mapped))
    }

    fn segment(&self, node: &Node<'_>) -> Result<usize, UnrollError> {
        let mut segment = i64::try_from(node.event.segment.unwrap_or(0))
            .map_err(|_| UnrollError::Invalid("segment index is too large"))?;
        if let Some(steps) = node.wire.get("segment_step") {
            for (round, step) in self.stack.iter().zip(array(steps)?) {
                let step = step
                    .as_i64()
                    .ok_or(UnrollError::Invalid("invalid segment step"))?;
                let offset = i64::try_from(round.offset)
                    .ok()
                    .and_then(|round| round.checked_mul(step))
                    .ok_or(UnrollError::Invalid("segment step overflows"))?;
                segment = segment
                    .checked_add(offset)
                    .ok_or(UnrollError::Invalid("segment step overflows"))?;
            }
        }
        usize::try_from(segment)
            .ok()
            .filter(|&segment| self.segment_count.is_none_or(|count| segment < count))
            .ok_or(UnrollError::Invalid(
                "event refers to an unknown timing segment",
            ))
    }

    fn event(&mut self, node: &Node<'_>, shift: Shift) -> Result<(), UnrollError> {
        let event = node.event;
        let wire = node.wire;
        let kind = match event.kind {
            EventKind::Drive => "drive",
            EventKind::Readout => "readout",
            EventKind::Wait => "wait",
            EventKind::Sync => "sync",
            EventKind::ToneUpdate => "frame_update",
            EventKind::Call => "submit",
            EventKind::Answer => "answer",
            EventKind::Loop => unreachable!("loops expand before individual events"),
        };
        let start = event
            .start_cycles
            .map(|start| shift.place(start))
            .transpose()?;
        let end = start
            .zip(event.duration_cycles)
            .map(|(start, duration)| start.add(duration))
            .transpose()?;
        let start = start.map(Cycle::json).transpose()?;
        let end = end.map(Cycle::json).transpose()?;
        let duration = event.duration_cycles.map(Cycle::json).transpose()?;
        let mut iteration = event.iteration.clone();
        for round in &self.stack {
            *iteration.get_mut(round.depth).ok_or(UnrollError::Invalid(
                "event has no iteration slot for its loop",
            ))? = Some(round.iteration);
        }
        if event.qudits.len() > 1 {
            return Err(UnrollError::Unsupported(
                "events that play on several carriers",
            ));
        }
        let (line, qudit) = match event.kind {
            EventKind::Sync => (Value::Null, None),
            EventKind::ToneUpdate if event.line.is_none() => (Value::Null, Some(-1)),
            EventKind::Call | EventKind::Answer => {
                let link = event
                    .link
                    .ok_or(UnrollError::Invalid("classical event has no link"))?;
                (json!(link), Some(-1))
            }
            _ => {
                let line = event
                    .line
                    .ok_or(UnrollError::Invalid("physical event has no line"))?;
                let (handle, carrier) = self.lines.event(line, event.qudits.first().copied())?;
                (json!(handle), Some(carrier))
            }
        };
        let mut flat = json!({
            "index": self.events.len(), "kind": kind, "line": line, "qudit": qudit,
            "start_cycles": start, "duration_cycles": duration,
            "end_cycles": end, "iteration": iteration, "segment": self.segment(node)?,
            "conditions": self.conditions(&event.conditions, &wire["conditions"])?,
        });
        if let Some(length) = wire.get("length") {
            flat["length"] = self.expression(length)?;
            flat["min_cycles"] = wire["min_cycles"].clone();
            flat["max_cycles"] = wire["max_cycles"].clone();
        }
        if let Some(operands) = wire.get("operands") {
            let operands = array(operands)?
                .iter()
                .map(|operand| self.expression(operand))
                .collect::<Result<Vec<_>, _>>()?;
            flat["operands"] = Value::Array(operands);
        }
        if matches!(event.kind, EventKind::Call | EventKind::Answer) {
            flat["link"] = flat["line"].clone();
            let function = event
                .function
                .as_deref()
                .ok_or(UnrollError::Invalid("classical event has no function"))?;
            flat["function"] = json!(function);
            if let Some(controller) = wire.get("controller") {
                flat["controller"] = controller.clone();
            }
            if event.kind == EventKind::Call {
                let measurements = array(&wire["measurements"])?
                    .iter()
                    .map(|readout| self.reference(event_id(readout)?, EventKind::Readout))
                    .collect::<Result<Vec<_>, _>>()?;
                flat["measurements"] = json!(measurements);
            } else {
                let wait = event
                    .wait
                    .as_deref()
                    .ok_or(UnrollError::Invalid("classical answer has no wait mode"))?;
                flat["wait"] = json!(wait);
                flat["timeout_ns"] = wire["timeout_ns"].clone();
            }
        }
        if let Some(tone) = wire.get("tone") {
            flat["tone"] = tone.clone();
            flat["frame_updates"] = self.frame_updates(&wire["frame_updates"], shift)?;
            if let Some(offset) = wire.get("phase_offset_rad") {
                flat["phase_offset_rad"] = offset.clone();
            }
        }
        if let Some(symbols) = wire.get("symbols") {
            if !symbols.is_object() {
                return Err(UnrollError::Invalid("event symbols must be a mapping"));
            }
            flat["symbols"] = symbols.clone();
        }
        if let Some(slot) = event.tone_slot {
            flat["tone_slot"] = json!(slot);
        }
        if event.kind == EventKind::Sync {
            flat["lines"] = json!(self.lines.sync(&event.lines)?);
        }
        if matches!(
            event.kind,
            EventKind::Drive | EventKind::Readout | EventKind::ToneUpdate
        ) {
            let [tone] = event.tones.as_slice() else {
                return Err(UnrollError::Invalid("a played event needs one tone"));
            };
            let steps = self
                .stack
                .iter()
                .zip(&tone.phase_step_rad)
                .filter_map(|(round, step)| step.map(|step| round.offset as f64 * step))
                .sum::<f64>();
            let raw_tone = &wire["tones"][0];
            flat["frequency_hz"] = raw_tone["frequency_hz"].clone();
            flat["phase_rad"] = match tone.phase_rad {
                Some(phase) if steps != 0.0 => json!(stepped_phase(phase, steps)?),
                _ => raw_tone["phase_rad"].clone(),
            };
            if event.kind == EventKind::ToneUpdate {
                flat["op"] = wire["op"].clone();
                flat["value"] = self.expression(&wire["value"])?;
            } else {
                let waveform = event
                    .waveform
                    .and_then(|id| self.waveforms.get(id))
                    .ok_or(UnrollError::Invalid("event refers to an unknown waveform"))?;
                flat["waveform"] = waveform.for_event(|expression| self.expression(expression))?;
                flat["amplitude"] = waveform.gain.clone().unwrap_or(Value::Null);
                if let Some(samples) = waveform.samples {
                    flat["samples"] = samples.clone();
                }
            }
        }
        if matches!(event.kind, EventKind::Readout | EventKind::Answer) {
            self.latest[node.id] = Some((event.kind, self.events.len()));
        }
        self.events.push(flat);
        Ok(())
    }
}

fn event_id(value: &Value) -> Result<usize, UnrollError> {
    value
        .as_u64()
        .and_then(|id| usize::try_from(id).ok())
        .ok_or(UnrollError::Invalid("invalid event reference"))
}

fn invalid_time() -> UnrollError {
    UnrollError::Invalid("loop placement overflows a cycle or iteration coordinate")
}

fn stepped_phase(phase: f64, steps: f64) -> Result<f64, UnrollError> {
    if steps == 0.0 {
        return Ok(phase);
    }
    let total = phase + steps;
    if !total.is_finite() {
        return Err(UnrollError::Invalid("phase step overflows"));
    }
    let remainder = total % TAU;
    let moved = if remainder > PI {
        remainder - TAU
    } else if remainder < -PI {
        remainder + TAU
    } else {
        remainder
    };
    Ok(if moved == -PI && total != moved {
        PI
    } else {
        moved
    })
}
