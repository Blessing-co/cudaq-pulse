// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    fmt::{self, Display},
};

use super::{
    Acquisition, Detail, DetailCondition, DetailEvent, DetailExpression, DetailLine, Pulse,
    PulseKind, RuntimeWaveformOperand, waveform_parameter_names,
};
use crate::{
    export::{Expression, ExpressionOp, ExpressionTerm, Scalar, ScalarKind, Waveform},
    formatting::{PythonFloat, PythonOption, PythonString, PythonTuple, write_python_tuple},
};

impl Detail {
    /// Display an event of this snapshot with its waveform and predicate values resolved.
    pub fn display_event<'a>(&'a self, event: DetailEvent<'a>) -> impl Display + 'a {
        EventDisplay {
            detail: self,
            event,
        }
    }

    /// Display an acquisition of this snapshot with its probe and integration weights resolved.
    pub fn display_acquisition<'a>(&'a self, acquisition: &'a Acquisition) -> impl Display + 'a {
        AcquisitionDisplay {
            detail: self,
            acquisition,
        }
    }

    fn line_fine_delay(&self, line: &DetailLine) -> Option<f64> {
        let delays = self.fine_delays.as_ref()?;
        let delay = line
            .target_role()
            .zip(line.qudit)
            .and_then(|key| delays.get(&key))
            .copied()
            .unwrap_or_default();
        Some(delay)
    }
}

impl Display for Detail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Detail(clock_ghz={}, lines=",
            PythonFloat(self.clock_ghz)
        )?;
        let lines: Vec<_> = self
            .controller_lines()
            .map(|(index, line, frequency)| LineDisplay {
                index,
                line,
                broadcast: self.broadcast_members(index),
                fine_delay: self.line_fine_delay(line),
                frequency,
            })
            .collect();
        PythonTuple(&lines).fmt(f)?;
        f.write_str(", events=")?;
        let events: Vec<_> = self
            .events()
            .map(|event| self.display_event(event))
            .collect();
        PythonTuple(&events).fmt(f)?;
        f.write_str(", acquisitions=")?;
        write_python_tuple(
            f,
            self.acquisitions
                .iter()
                .map(|row| self.display_acquisition(row)),
        )?;
        f.write_str(")")
    }
}

struct LineDisplay<'a> {
    index: usize,
    line: &'a DetailLine,
    broadcast: Option<&'a [i64]>,
    fine_delay: Option<f64>,
    frequency: Option<f64>,
}

impl Display for LineDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{{'line': {}, 'role': {}, 'qudit': {}",
            self.index,
            PythonString(&self.line.role),
            PythonOption(self.line.qudit),
        )?;
        if let Some(slot) = self.line.slot {
            write!(f, ", 'slot': {slot}")?;
        }
        if let Some(members) = self.broadcast {
            write!(f, ", 'qudits': {members:?}, 'broadcast': True")?;
        }
        if let Some(delay) = self.fine_delay {
            write!(f, ", 'fine_delay_ns': {}", PythonFloat(delay))?;
        }
        if let Some(frequency) = self.frequency {
            write!(f, ", 'native_frequency_hz': {}", PythonFloat(frequency))?;
        }
        f.write_str("}")
    }
}

struct EventDisplay<'a> {
    detail: &'a Detail,
    event: DetailEvent<'a>,
}

impl Display for EventDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (iteration, conditions) = match self.event {
            DetailEvent::Pulse(pulse) => {
                write_pulse(f, self.detail, pulse)?;
                (&pulse.iteration, &pulse.conditions)
            }
            DetailEvent::Wait(wait) => {
                write!(
                    f,
                    "Wait(index={}, line={}, start_cycles={}, duration_cycles={}",
                    wait.index,
                    PythonOption(wait.line),
                    PythonOption(wait.start_cycles),
                    PythonOption(wait.duration_cycles),
                )?;
                (&wait.iteration, &wait.conditions)
            }
            DetailEvent::ToneChange(change) => {
                write!(
                    f,
                    "ToneChange(index={}, line={}, start_cycles={}, change={}, value={}, frequency_hz={}, phase_rad={}",
                    change.index,
                    PythonOption(change.line),
                    PythonOption(change.start_cycles),
                    PythonString(&change.change),
                    PythonOption(change.value.map(|index| DetailValue::new(
                        self.detail,
                        index,
                        None
                    ))),
                    PythonOption(change.frequency_hz.map(PythonFloat)),
                    PythonOption(change.phase_rad.map(PythonFloat)),
                )?;
                (&change.iteration, &change.conditions)
            }
        };
        write!(f, ", iteration={}, conditions=", PythonTuple(iteration))?;
        write_python_tuple(
            f,
            conditions
                .iter()
                .map(|condition| ConditionDisplay(self.detail, condition)),
        )?;
        f.write_str(")")
    }
}

fn write_pulse(f: &mut fmt::Formatter<'_>, detail: &Detail, pulse: &Pulse) -> fmt::Result {
    let kind = match pulse.kind {
        PulseKind::Drive => "drive",
        PulseKind::Readout => "readout",
        PulseKind::Probe => "probe",
    };
    write!(
        f,
        "Pulse(index={}, kind={}, line={}, qudit={}, start_cycles={}, duration_cycles={}, waveform={}, frequency_hz={}, phase_rad={}",
        pulse.index,
        PythonString(kind),
        PythonOption(pulse.line),
        PythonOption(pulse.qudit),
        PythonOption(pulse.start_cycles),
        PythonOption(pulse.duration_cycles),
        PythonOption(pulse.waveform(detail).map(|waveform| {
            WaveformDisplay {
                waveform,
                detail,
                operands: detail
                    .waveform_operands
                    .get(&pulse.index)
                    .map(Vec::as_slice)
                    .unwrap_or_default(),
            }
        })),
        PythonOption(pulse.frequency_hz.map(PythonFloat)),
        PythonOption(pulse.phase_rad.map(PythonFloat)),
    )
}

struct AcquisitionDisplay<'a> {
    detail: &'a Detail,
    acquisition: &'a Acquisition,
}

impl Display for AcquisitionDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let row = self.acquisition;
        let probe = self
            .detail
            .pulses
            .get(row.probe)
            .map(|pulse| self.detail.display_event(DetailEvent::Pulse(pulse)));
        write!(
            f,
            "Acquisition(probe={}, index={}, offset_cycles={}, window_start_cycles={}, window_cycles={}, weights={}, levels=",
            PythonOption(probe),
            row.index,
            PythonOption(row.offset_cycles),
            PythonOption(row.window_start_cycles),
            PythonOption(row.window_cycles),
            PythonOption(
                self.detail
                    .waveform(row.weights)
                    .map(|waveform| WaveformDisplay {
                        waveform,
                        detail: self.detail,
                        operands: &[],
                    })
            ),
        )?;
        write_python_tuple(f, row.levels.iter().map(LevelDisplay))?;
        write!(f, ", detector={})", PythonOption(row.detector))
    }
}

struct LevelDisplay<'a>(&'a [f64; 3]);

impl Display for LevelDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_python_tuple(f, self.0.iter().copied().map(PythonFloat))
    }
}

struct ConditionDisplay<'a>(&'a Detail, &'a DetailCondition);

impl Display for ConditionDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let condition = self.1;
        let arm = if condition.arm { "True" } else { "False" };
        write!(
            f,
            "{{'branch': {}, 'arm': {arm}, 'readouts': {:?}, 'answers': {:?}, 'test': {}",
            condition.branch,
            condition.readouts,
            condition.answers,
            PythonString(&condition.test),
        )?;
        if let Some(result) = condition.result {
            write!(f, ", 'result': {result}")?;
        }
        if let Some(expression) = condition.expression {
            write!(
                f,
                ", 'expression': {}",
                DetailValue::new(self.0, expression, Some(condition))
            )?;
        }
        if let Some(measurements) = &condition.measurements {
            write!(f, ", 'measurements': {measurements:?}")?;
        }
        f.write_str("}")
    }
}

#[derive(Clone, Copy)]
struct DetailValue<'a> {
    detail: &'a Detail,
    index: usize,
    condition: Option<&'a DetailCondition>,
}

impl<'a> DetailValue<'a> {
    fn new(detail: &'a Detail, index: usize, condition: Option<&'a DetailCondition>) -> Self {
        Self {
            detail,
            index,
            condition,
        }
    }

    fn named_terms(&self) -> Vec<usize> {
        let mut reached = BTreeMap::<usize, usize>::new();
        let mut remaining = vec![self.index];
        while let Some(index) = remaining.pop() {
            if let Some(DetailExpression::Operation { operands, .. }) =
                self.detail.expression(index)
            {
                let uses = reached.entry(index).or_default();
                *uses += 1;
                if *uses == 1 {
                    remaining.extend(operands);
                }
            }
        }

        // The native writer names shared operations and bounds the depth
        // of inline operations. Operand indices precede their parents.
        const MAX_INLINE_DEPTH: usize = 65;
        let mut names = Vec::new();
        let mut depths = BTreeMap::new();
        for (index, uses) in reached {
            let Some(DetailExpression::Operation { operands, .. }) = self.detail.expression(index)
            else {
                continue;
            };
            let mut depth = 1 + operands
                .iter()
                .filter_map(|operand| depths.get(operand).copied())
                .max()
                .unwrap_or_default();
            if index != self.index && (uses > 1 || depth >= MAX_INLINE_DEPTH) {
                names.push(index);
                depth = 0;
            }
            depths.insert(index, depth);
        }
        names
    }

    fn fmt_term(
        &self,
        f: &mut fmt::Formatter<'_>,
        names: &[usize],
        include_table: bool,
    ) -> fmt::Result {
        match self.detail.expression(self.index) {
            Some(DetailExpression::Number(number)) => write_text_number(f, *number),
            Some(DetailExpression::Constant(value)) => {
                f.write_str("{'const': ")?;
                match value {
                    Scalar::Int(number) => write_text_number(f, *number as f64)?,
                    Scalar::Float(number) => write_text_number(f, *number)?,
                    _ => ScalarDisplay(*value).fmt(f)?,
                }
                f.write_str("}")
            }
            Some(DetailExpression::Readout(index)) => {
                let readouts = self
                    .condition
                    .map(|condition| condition.readouts.as_slice());
                write!(f, "{{'readout': {}}}", event_index(*index, readouts))
            }
            Some(DetailExpression::Answer { event, result }) => {
                let answers = self.condition.map(|condition| condition.answers.as_slice());
                write!(
                    f,
                    "{{'answer': {}, 'result': {result}}}",
                    event_index(*event, answers)
                )
            }
            Some(DetailExpression::Unknown(name)) => {
                write!(f, "{{'unknown': {}}}", PythonString(name))
            }
            Some(DetailExpression::Operation {
                name,
                scalar_type,
                operands,
            }) => {
                f.write_str("{")?;
                if include_table && !names.is_empty() {
                    f.write_str("'terms': ")?;
                    write_list(
                        f,
                        names.iter().map(|&index| IndexedTerm {
                            value: Self { index, ..*self },
                            names,
                            reference: false,
                        }),
                    )?;
                    f.write_str(", ")?;
                }
                write!(
                    f,
                    "'op': {}, 'type': {}, 'of': ",
                    PythonString(name),
                    PythonString(scalar_type),
                )?;
                write_list(
                    f,
                    operands.iter().map(|&index| IndexedTerm {
                        value: Self { index, ..*self },
                        names,
                        reference: true,
                    }),
                )?;
                f.write_str("}")
            }
            None => f.write_str("None"),
        }
    }
}

impl Display for DetailValue<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_term(f, &self.named_terms(), true)
    }
}

struct IndexedTerm<'a> {
    value: DetailValue<'a>,
    names: &'a [usize],
    reference: bool,
}

impl Display for IndexedTerm<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.reference
            && let Ok(term) = self.names.binary_search(&self.value.index)
        {
            return write!(f, "{{'term': {term}}}");
        }
        self.value.fmt_term(f, self.names, false)
    }
}

fn write_text_number(f: &mut fmt::Formatter<'_>, number: f64) -> fmt::Result {
    if number.is_finite() && number == number.trunc() && number.abs() < 1e17 {
        (number as i64).fmt(f)
    } else {
        PythonFloat(number).fmt(f)
    }
}

fn event_index(index: i64, condition_records: Option<&[i64]>) -> i64 {
    usize::try_from(index)
        .ok()
        .and_then(|index| condition_records?.get(index))
        .copied()
        .unwrap_or(index)
}

struct ScalarDisplay(Scalar);

impl Display for ScalarDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Scalar::Bool(true) => f.write_str("True"),
            Scalar::Bool(false) => f.write_str("False"),
            Scalar::Int(value) => value.fmt(f),
            Scalar::Float(value) => PythonFloat(value).fmt(f),
        }
    }
}

struct WaveformExpression<'a>(&'a Expression);

impl Display for WaveformExpression<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self.0 {
            Expression::Scalar(value) => ScalarDisplay(value).fmt(f),
            Expression::Constant { value } => write!(f, "{{'const': {}}}", ScalarDisplay(value)),
            Expression::Answer { answer, result } => {
                write!(f, "{{'answer': {answer}, 'result': {result}}}")
            }
            Expression::Readout { readout } => write!(f, "{{'readout': {readout}}}"),
            Expression::Shared { term } => write!(f, "{{'term': {term}}}"),
            Expression::Operation(ref term) => ExportedTerm(term).fmt(f),
        }
    }
}

struct ExportedTerm<'a>(&'a ExpressionTerm);

impl Display for ExportedTerm<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let term = self.0;
        f.write_str("{")?;
        if !term.terms.is_empty() {
            f.write_str("'terms': ")?;
            write_list(f, term.terms.iter().map(ExportedTerm))?;
            f.write_str(", ")?;
        }
        let op = match term.op {
            ExpressionOp::Add => "add",
            ExpressionOp::Sub => "sub",
            ExpressionOp::Mul => "mul",
            ExpressionOp::Div => "div",
            ExpressionOp::Neg => "neg",
            ExpressionOp::Max => "max",
            ExpressionOp::Min => "min",
            ExpressionOp::Eq => "eq",
            ExpressionOp::Ne => "ne",
            ExpressionOp::Lt => "lt",
            ExpressionOp::Le => "le",
            ExpressionOp::Gt => "gt",
            ExpressionOp::Ge => "ge",
            ExpressionOp::FloorDiv => "floor_div",
            ExpressionOp::Rem => "rem",
            ExpressionOp::ToFloat => "to_float",
            ExpressionOp::ToInt => "to_int",
            ExpressionOp::ControllerCycles => "controller_cycles",
            ExpressionOp::Select => "select",
        };
        let kind = match term.kind {
            ScalarKind::Bool => "bool",
            ScalarKind::Int => "int",
            ScalarKind::Float => "float",
        };
        write!(f, "'op': '{op}', 'type': '{kind}', 'of': ")?;
        write_list(f, term.of.iter().map(WaveformExpression))?;
        for (name, value) in [
            ("num", term.num),
            ("den", term.den),
            ("timestep", term.timestep),
        ] {
            if let Some(value) = value {
                write!(f, ", '{name}': {value}")?;
            }
        }
        f.write_str("}")
    }
}

struct WaveformDisplay<'a> {
    waveform: &'a Waveform,
    detail: &'a Detail,
    operands: &'a [RuntimeWaveformOperand],
}

impl Display for WaveformDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut next_node = 0;
        self.write_node(f, self.waveform, &mut next_node)
    }
}

impl WaveformDisplay<'_> {
    fn write_node(
        &self,
        f: &mut fmt::Formatter<'_>,
        waveform: &Waveform,
        next_node: &mut usize,
    ) -> fmt::Result {
        write!(f, "{{'shape': {}", PythonString(&waveform.shape))?;
        if let Some(name) = &waveform.name {
            write!(f, ", 'name': {}", PythonString(name))?;
        }
        if let Some(params) = &waveform.params {
            f.write_str(", 'params': {")?;
            let names = waveform_parameter_names(&waveform.shape);
            let ordered = names
                .iter()
                .filter_map(|&name| params.get(name).map(|value| (name, value)));
            let extra = params
                .iter()
                .filter(|(name, _)| !names.contains(&name.as_str()))
                .map(|(name, value)| (name.as_str(), value));
            for (index, (name, value)) in ordered.chain(extra).enumerate() {
                if index != 0 {
                    f.write_str(", ")?;
                }
                write!(
                    f,
                    "{}: {}",
                    PythonString(name),
                    PythonOption(value.as_ref().map(WaveformExpression))
                )?;
            }
            f.write_str("}")?;
        }
        if !waveform.samples.is_empty() {
            f.write_str(", 'samples': ")?;
            write_list(f, waveform.samples.iter().copied().map(PythonFloat))?;
        }
        if !waveform.values.is_empty() {
            f.write_str(", 'values': ")?;
            write_list(
                f,
                waveform
                    .values
                    .iter()
                    .map(|value| PythonOption(value.as_ref().map(WaveformExpression))),
            )?;
        }
        if !waveform.of.is_empty() {
            f.write_str(", 'of': [")?;
            for (index, child) in waveform.of.iter().enumerate() {
                if index != 0 {
                    f.write_str(", ")?;
                }
                self.write_node(f, child, next_node)?;
            }
            f.write_str("]")?;
        }
        for (key, value) in [("id", &waveform.id), ("shape_id", &waveform.shape_id)] {
            if let Some(value) = value {
                write!(f, ", '{key}': {}", PythonString(value))?;
            }
        }
        let node = *next_node;
        *next_node += 1;
        let first = self.operands.partition_point(|operand| operand.node < node);
        let mut runtime = self.operands[first..]
            .iter()
            .take_while(|operand| operand.node == node)
            .peekable();
        if runtime.peek().is_some() {
            f.write_str(", 'runtime': {")?;
            for (index, operand) in runtime.enumerate() {
                if index != 0 {
                    f.write_str(", ")?;
                }
                let names = waveform_parameter_names(&waveform.shape);
                if let Some(name) = waveform
                    .params
                    .as_ref()
                    .and_then(|_| names.get(operand.parameter))
                {
                    write!(f, "{}: ", PythonString(name))?;
                } else {
                    write!(f, "'{}': ", operand.parameter)?;
                }
                DetailValue::new(self.detail, operand.expression, None).fmt(f)?;
            }
            f.write_str("}")?;
        }
        f.write_str("}")
    }
}

fn write_list(
    f: &mut fmt::Formatter<'_>,
    values: impl Iterator<Item = impl Display>,
) -> fmt::Result {
    f.write_str("[")?;
    for (index, value) in values.enumerate() {
        if index != 0 {
            f.write_str(", ")?;
        }
        value.fmt(f)?;
    }
    f.write_str("]")
}
