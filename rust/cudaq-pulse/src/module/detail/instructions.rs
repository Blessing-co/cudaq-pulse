// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, mem};

use cudaq_pulse_sys as sys;

use super::{Buffer, Module, OPERATION, check_status, expression_index, invalid, section};
use crate::{
    Error,
    controller::{DriveLine, ReadoutLine, ReadoutSource},
    formatting::PythonString,
    system::ControllerConfiguration,
};

pub(crate) struct InstructionEvent {
    pub kind: InstructionKind,
    pub start: Option<i64>,
    pub first_iteration: bool,
}

pub(crate) enum InstructionKind {
    Line {
        line: usize,
        answers: Vec<usize>,
    },
    Sync(Vec<usize>),
    Submit {
        link: i64,
        instance: Option<usize>,
        measurements: Vec<usize>,
    },
    Answer {
        link: i64,
        instance: Option<usize>,
    },
    Loop {
        trips: u64,
        first: bool,
        end: usize,
    },
    Global {
        line: Option<usize>,
    },
}

impl Module {
    pub(crate) fn instruction_events(&self) -> Result<Vec<InstructionEvent>, Error> {
        let (raw, storage) = self.instruction_table()?;
        read_events(&raw, &storage)
    }

    pub(crate) fn condition_readout_violations(
        &self,
        most: Option<u64>,
        configuration: Option<ControllerConfiguration<'_>>,
    ) -> Result<Vec<String>, Error> {
        if most == Some(0) {
            return Err(Error::UnsupportedControllerReport(
                "Controller.max_condition_readouts must be a positive integer",
            ));
        }
        let feedback = configuration
            .map(FeedbackRouting::for_controller)
            .transpose()?
            .flatten();
        if most.is_none() && feedback.is_none() {
            return Ok(Vec::new());
        }
        let (raw, storage) = self.instruction_table()?;
        // SAFETY: These columns belong to the successful native detail table.
        let (strings, lines, kinds, event_lines, starts, present, spans, conditions, integers) = unsafe {
            (
                storage.table_strings(raw.strings, OPERATION)?,
                storage.column(raw.lines, raw.line_count, OPERATION)?,
                storage.column(raw.kinds, raw.count, OPERATION)?,
                storage.column(raw.event_lines, raw.count, OPERATION)?,
                storage.column(raw.starts, raw.count, OPERATION)?,
                storage.column(raw.present, raw.count, OPERATION)?,
                storage.column(raw.conditions, raw.count, OPERATION)?,
                storage.column(raw.condition_rows, raw.condition_count, OPERATION)?,
                storage.column(raw.integers.data, raw.integers.count, OPERATION)?,
            )
        };
        let line_at = |index: usize| {
            let line = usize::try_from(*event_lines.get(index)?).ok()?;
            lines.get(line)
        };
        let mut violations = Vec::new();
        for (index, &span) in spans.iter().enumerate() {
            if span.count == 0 {
                continue;
            }
            let kind = strings.get(kinds[index])?;
            let Some(line) = line_at(index).filter(|_| !matches!(kind, "submit" | "answer")) else {
                continue;
            };
            let mut seen = BTreeSet::new();
            let mut readouts = Vec::new();
            for condition in section(conditions, span)? {
                for &reference in section(integers, condition.readouts)? {
                    if seen.insert(reference) {
                        let source = usize::try_from(reference)
                            .ok()
                            .and_then(line_at)
                            .ok_or_else(|| {
                                invalid("condition refers to an unknown readout line")
                            })?;
                        readouts.push(source.qudit);
                    }
                }
            }
            let role = strings.get(line.role)?;
            let sources = feedback
                .as_ref()
                .filter(|_| role == "drive")
                .and_then(|routing| routing.sources(line.qudit));
            let exceeded = most.filter(|&most| readouts.len() as u64 > most);
            if exceeded.is_none() && sources.is_none() {
                continue;
            }
            let at = if present[index] & 1 == 0 {
                String::new()
            } else {
                format!(" at cycle {}", starts[index])
            };
            let what = format!("the {kind} on the {role} line of qudit {}{at}", line.qudit);
            if let Some(most) = exceeded {
                let qudits = readouts
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                violations.push(format!(
                    "{what} depends on {} readouts (qudits {qudits}, in nested measured branches); the controller decides on at most {most} (max_condition_readouts)",
                    readouts.len(),
                ));
            }
            if let (Some(routing), Some(sources)) = (&feedback, sources) {
                routing.check(&what, sources, &readouts, &mut violations);
            }
        }
        Ok(violations)
    }

    fn instruction_table(&self) -> Result<(sys::cqp_detail_table, Buffer), Error> {
        // SAFETY: The output table consists of scalars and nullable pointers.
        let mut raw: sys::cqp_detail_table = unsafe { mem::zeroed() };
        raw.size = mem::size_of_val(&raw);
        // SAFETY: The module is live and the output has the requested capacity.
        let status = unsafe {
            sys::cqp_module_detail(self.raw.as_ptr(), sys::CQP_DETAIL_INSTRUCTIONS, &mut raw)
        };
        let storage = Buffer(raw.storage);
        check_status(status)?;
        Ok((raw, storage))
    }
}

struct FeedbackRouting {
    drives: Vec<DriveLine>,
    readouts: Vec<ReadoutLine>,
}

impl FeedbackRouting {
    fn for_controller(configuration: ControllerConfiguration<'_>) -> Result<Option<Self>, Error> {
        let drives = configuration
            .drive_lines()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                Error::UnsupportedControllerReport("invalid drive line in feedback wiring")
            })?;
        if drives
            .iter()
            .all(|line| line.options().feedback_from.is_none())
        {
            return Ok(None);
        }
        let readouts = configuration
            .readout_lines()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| {
                Error::UnsupportedControllerReport("invalid readout line in feedback wiring")
            })?;
        Ok(Some(Self { drives, readouts }))
    }

    fn sources(&self, qudit: i64) -> Option<&[ReadoutSource]> {
        self.drives
            .iter()
            .filter(|line| line.qudits().contains(&qudit))
            .min_by_key(|line| line.options().line.name.is_some())?
            .options()
            .feedback_from
            .as_deref()
    }

    fn check(
        &self,
        what: &str,
        allowed: &[ReadoutSource],
        readouts: &[i64],
        violations: &mut Vec<String>,
    ) {
        for qudit in readouts {
            let line = self
                .readouts
                .iter()
                .filter(|line| line.qudits().contains(qudit))
                .min_by_key(|line| line.options().name.is_some());
            if line.is_some_and(|line| {
                allowed.iter().any(|source| match source {
                    ReadoutSource::Qudit(carrier) => line.qudits().contains(carrier),
                    ReadoutSource::Name(name) => line.options().name.as_ref() == Some(name),
                })
            }) {
                continue;
            }
            let location = line.map_or_else(String::new, |line| match &line.options().name {
                Some(name) => format!(" on the readout line {}", PythonString(name)),
                None if line.qudits().len() == 1 => {
                    format!(" on the readout line of qudit {qudit}")
                }
                None => {
                    let qudits = line
                        .qudits()
                        .iter()
                        .map(i64::to_string)
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!(" on the readout line of qudits {qudits}")
                }
            });
            let allowed = if allowed.is_empty() {
                "no readout line".into()
            } else {
                allowed
                    .iter()
                    .map(|source| match source {
                        ReadoutSource::Qudit(carrier) => carrier.to_string(),
                        ReadoutSource::Name(name) => PythonString(name).to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            violations.push(format!(
                "{what} branches on the readout of qudit {qudit}{location}; the drive line takes feedback only from {allowed} (DriveLine.feedback_from)",
            ));
        }
    }
}

fn read_events(
    raw: &sys::cqp_detail_table,
    storage: &Buffer,
) -> Result<Vec<InstructionEvent>, Error> {
    // SAFETY: These columns are part of the successful native result and its
    // owning buffer. Buffer checks the size and provenance of every slice.
    let (strings, kinds, lines, qudits, starts, present, iterations, joined, refs, integers, loops) = unsafe {
        (
            storage.table_strings(raw.strings, OPERATION)?,
            storage.column(raw.kinds, raw.count, OPERATION)?,
            storage.column(raw.event_lines, raw.count, OPERATION)?,
            storage.column(raw.qudits, raw.count, OPERATION)?,
            storage.column(raw.starts, raw.count, OPERATION)?,
            storage.column(raw.present, raw.count, OPERATION)?,
            storage.column(raw.iterations, raw.count, OPERATION)?,
            storage.column(raw.joined, raw.count, OPERATION)?,
            storage.column(raw.refs, raw.count, OPERATION)?,
            storage.column(raw.integers.data, raw.integers.count, OPERATION)?,
            storage.column(raw.loops, raw.loop_count, OPERATION)?,
        )
    };
    let kinds = kinds
        .iter()
        .map(|&kind| strings.get(kind))
        .collect::<Result<Vec<_>, _>>()?;
    let answers = kinds
        .contains(&"answer")
        .then(|| Answers::new(raw, storage, integers))
        .transpose()?;
    let mut loops = loops.iter();
    let mut events = Vec::with_capacity(raw.count);
    let mut ends = vec![raw.count];
    for (index, kind) in kinds.into_iter().enumerate() {
        while ends.last() == Some(&index) {
            ends.pop();
        }
        let kind = match kind {
            "drive" | "readout" | "probe" | "wait" => {
                let line = usize::try_from(lines[index])
                    .ok()
                    .filter(|&line| line < raw.line_count)
                    .ok_or_else(|| invalid("an instruction refers to an unknown line"))?;
                InstructionKind::Line {
                    line,
                    answers: answers
                        .as_ref()
                        .map_or_else(|| Ok(Vec::new()), |answers| answers.for_event(index))?,
                }
            }
            "sync" => InstructionKind::Sync(indices(section(integers, joined[index])?)),
            "submit" => InstructionKind::Submit {
                link: lines[index],
                instance: usize::try_from(qudits[index]).ok(),
                measurements: indices(section(integers, refs[index])?),
            },
            "answer" => InstructionKind::Answer {
                link: lines[index],
                instance: usize::try_from(qudits[index]).ok(),
            },
            "loop" => {
                let row = loops
                    .next()
                    .filter(|row| row.event == index)
                    .ok_or_else(|| invalid("missing instruction loop metadata"))?;
                let end = (index + 1)
                    .checked_add(row.body_count)
                    .filter(|end| ends.last().is_some_and(|outer| end <= outer))
                    .ok_or_else(|| invalid("an instruction loop extends past its parent"))?;
                ends.push(end);
                InstructionKind::Loop {
                    trips: u64::try_from(row.trips)
                        .map_err(|_| invalid("an instruction loop has a negative trip count"))?,
                    first: row.first_iteration == 0,
                    end,
                }
            }
            _ => InstructionKind::Global {
                line: usize::try_from(lines[index])
                    .ok()
                    .filter(|&line| line < raw.line_count),
            },
        };
        events.push(InstructionEvent {
            kind,
            start: (present[index] & 1 != 0).then_some(starts[index]),
            first_iteration: section(integers, iterations[index])?
                .iter()
                .all(|&iteration| iteration <= 0),
        });
    }
    if loops.next().is_some() {
        return Err(invalid("unexpected instruction loop metadata"));
    }
    Ok(events)
}

fn indices(values: &[i64]) -> Vec<usize> {
    values
        .iter()
        .filter_map(|&value| usize::try_from(value).ok())
        .collect()
}

struct Answers<'a> {
    integers: &'a [i64],
    conditions: &'a [sys::cqp_walk_range],
    condition_rows: &'a [sys::cqp_detail_condition],
    runtime_indices: &'a [i32],
    runtime: &'a [sys::cqp_detail_runtime_value],
    tone_updates: &'a [sys::cqp_detail_tone_state_update],
    waveform_operands: &'a [sys::cqp_detail_waveform_operand],
    expressions: &'a [sys::cqp_detail_expression],
    expression_indices: &'a [i32],
}

impl<'a> Answers<'a> {
    fn new(
        raw: &sys::cqp_detail_table,
        storage: &'a Buffer,
        integers: &'a [i64],
    ) -> Result<Self, Error> {
        // SAFETY: The native table and its buffer are valid after success.
        unsafe {
            Ok(Self {
                integers,
                conditions: storage.column(raw.conditions, raw.count, OPERATION)?,
                condition_rows: storage.column(
                    raw.condition_rows,
                    raw.condition_count,
                    OPERATION,
                )?,
                runtime_indices: storage.column(raw.runtime_indices, raw.count, OPERATION)?,
                runtime: storage.column(raw.runtime_values, raw.runtime_value_count, OPERATION)?,
                tone_updates: storage.column(
                    raw.tone_state_updates,
                    raw.tone_state_update_count,
                    OPERATION,
                )?,
                waveform_operands: storage.column(
                    raw.waveform_operands,
                    raw.waveform_operand_count,
                    OPERATION,
                )?,
                expressions: storage.column(raw.expressions, raw.expression_count, OPERATION)?,
                expression_indices: storage.column(
                    raw.expression_indices,
                    raw.expression_index_count,
                    OPERATION,
                )?,
            })
        }
    }

    fn for_event(&self, index: usize) -> Result<Vec<usize>, Error> {
        let mut answers = BTreeSet::new();
        self.condition_answers(self.conditions[index], &mut answers)?;
        if let Some(runtime) = expression_index(self.runtime_indices[index], self.runtime.len())? {
            let runtime = &self.runtime[runtime];
            let mut roots = vec![runtime.length];
            for operand in section(self.waveform_operands, runtime.waveform)? {
                roots.push(operand.expression);
            }
            for update in section(self.tone_updates, runtime.updates)? {
                roots.push(update.expression);
                self.condition_answers(update.conditions, &mut answers)?;
            }
            self.expression_answers(roots, &mut answers)?;
        }
        Ok(answers.into_iter().collect())
    }

    fn condition_answers(
        &self,
        span: sys::cqp_walk_range,
        answers: &mut BTreeSet<usize>,
    ) -> Result<(), Error> {
        for row in section(self.condition_rows, span)? {
            answers.extend(indices(section(self.integers, row.answers)?));
        }
        Ok(())
    }

    fn expression_answers(
        &self,
        mut roots: Vec<i32>,
        answers: &mut BTreeSet<usize>,
    ) -> Result<(), Error> {
        let mut visited = BTreeSet::new();
        while let Some(raw) = roots.pop() {
            let Some(index) = expression_index(raw, self.expressions.len())? else {
                continue;
            };
            if !visited.insert(index) {
                continue;
            }
            let expression = &self.expressions[index];
            if u32::from(expression.kind) == sys::CQP_EXPRESSION_ANSWER {
                answers.extend(usize::try_from(expression.event).ok());
            } else if u32::from(expression.kind) == sys::CQP_EXPRESSION_OPERATION {
                roots.extend_from_slice(section(self.expression_indices, expression.operands)?);
            }
        }
        Ok(())
    }
}
