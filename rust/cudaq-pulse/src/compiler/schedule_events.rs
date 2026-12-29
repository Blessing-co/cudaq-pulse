// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use super::CompiledState;
use crate::{
    CompileError, CompiledKernel, Error, Event, EventKind, EventLayout, EventTable, Module,
    NumericType, ReadOptions, Scheduled,
};

const INLINE_LIMIT: i64 = 10_000;

/// A program's timed operations in program order, including both arms of a
/// measured branch. Large loops and called definitions are expanded on demand.
#[derive(Clone, Debug)]
pub struct ScheduleEvents {
    table: EventTable,
    root: Option<Block>,
}

impl ScheduleEvents {
    fn from_table(table: EventTable) -> Result<Self, Error> {
        let root = if table.layout == EventLayout::Flat {
            None
        } else {
            let definitions = table
                .definitions
                .iter()
                .map(|definition| (definition.name.as_str(), definition.events.clone()))
                .collect();
            Some(
                ScheduleTree {
                    events: table.events(),
                    definitions,
                    blocks: BTreeMap::new(),
                }
                .block(0..table.root_events().len())?,
            )
        };
        Ok(Self { table, root })
    }

    /// Number of timed operations, counting every loop iteration and call.
    pub fn len(&self) -> usize {
        self.root
            .as_ref()
            .map_or_else(|| self.table.root_events().len(), |root| root.len)
    }

    /// Whether the program contains no timed operations.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read one timed operation by its index in the expanded schedule.
    pub fn get(&self, index: usize) -> Option<Event> {
        if index >= self.len() {
            return None;
        }
        let Some(mut block) = self.root.as_ref() else {
            return self.table.root_events().get(index).cloned();
        };
        let mut offset = index;
        let mut rounds = Vec::new();
        let mut base = Some(0);
        let mut bound_lines: Option<Vec<i64>> = None;
        loop {
            let at = block
                .entries
                .partition_point(|entry| entry.offset <= offset)
                - 1;
            let entry = &block.entries[at];
            let source = &self.table.events()[entry.event];
            offset -= entry.offset;
            match &source.kind {
                EventKind::Loop { .. } => {
                    block = entry.child.as_deref().expect("loop body");
                    rounds.push(offset / block.len);
                    offset %= block.len;
                }
                EventKind::Call { lines, .. } => {
                    base = shifted_start(source, base, &rounds);
                    rounds.clear();
                    bound_lines = Some(match bound_lines {
                        Some(parent) => lines.iter().map(|&line| resolve(&parent, line)).collect(),
                        None => lines.clone(),
                    });
                    block = entry.child.as_deref().expect("called body");
                }
                EventKind::Timed { .. } => {
                    let mut event = source.clone();
                    event.start_cycles = shifted_start(source, base, &rounds);
                    event.shifts.clear();
                    event.subtree_end = index + 1;
                    if let Some(lines) = &bound_lines
                        && let EventKind::Timed {
                            kind, line, qudit, ..
                        } = &mut event.kind
                        && !matches!(kind.as_str(), "submit" | "answer")
                    {
                        *line = resolve(lines, *line);
                        let id = resolve(&self.table.qudits_by_line, *line);
                        *qudit = (id != -1).then_some(id);
                    }
                    return Some(event);
                }
            }
        }
    }

    /// Iterate over timed operations without materializing the whole schedule.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Event> + DoubleEndedIterator + '_ {
        (0..self.len()).map(|index| self.get(index).expect("index is within the schedule"))
    }
}

impl Scheduled {
    /// Read the drives, measurements, waits, and classical timing events.
    /// Each executed loop iteration appears separately in the sequence.
    #[doc = include_str!("../python_links/compiler/Scheduled/schedule.md")]
    pub fn schedule(&self) -> Result<ScheduleEvents, Error> {
        ScheduleEvents::from_table(self.events(INLINE_LIMIT)?)
    }
}

impl CompiledKernel {
    /// Read scheduled operations before binding the kernel's floating-point
    /// arguments. A bounded wait uses its shortest duration in this view.
    /// Use `lower` or `lower_placed` to inspect a call specialized on integer
    /// arguments or runtime qudits.
    #[doc = include_str!("../python_links/compiler/CompiledKernel/schedule.md")]
    pub fn schedule(&self) -> Result<ScheduleEvents, CompileError> {
        if let Some(slots) = &self.state.runtime_qudits {
            return Err(CompileError::CarrierCount {
                expected: slots.count,
                found: 0,
            });
        }
        if self
            .state
            .parameters
            .iter()
            .any(|parameter| parameter.dtype == NumericType::I64)
        {
            return Err(CompileError::ArgumentCount {
                expected: self.state.parameters.len(),
                found: 0,
            });
        }
        if self.state.parameters.is_empty() {
            return Ok(ScheduleEvents::from_table(
                self.state.source.events(INLINE_LIMIT)?,
            )?);
        }

        let placed = self.state.schedule_symbolic_source()?;
        let events = placed
            .as_ref()
            .unwrap_or(&self.state.source)
            .events(INLINE_LIMIT)?;
        Ok(ScheduleEvents::from_table(events)?)
    }
}

impl CompiledState {
    pub(super) fn schedule_symbolic_source(&self) -> Result<Option<Module>, Error> {
        // Leave the source symbolic so each call can still use its own timing.
        let module = Module::read(&self.source.serialize()?, &ReadOptions::default())?;
        if !self.passes.is_empty() {
            module.run_prepared_passes(&self.passes)?;
        }
        Ok(module.schedule(&self.schedule).is_ok().then_some(module))
    }
}

#[derive(Clone, Debug, Default)]
struct Block {
    entries: Vec<Entry>,
    len: usize,
}

#[derive(Clone, Debug)]
struct Entry {
    offset: usize,
    event: usize,
    child: Option<Arc<Block>>,
}

struct ScheduleTree<'a> {
    events: &'a [Event],
    definitions: BTreeMap<&'a str, Range<usize>>,
    blocks: BTreeMap<&'a str, Option<Arc<Block>>>,
}

impl<'a> ScheduleTree<'a> {
    fn block(&mut self, range: Range<usize>) -> Result<Block, Error> {
        let mut block = Block::default();
        let mut index = range.start;
        while index < range.end {
            let event = &self.events[index];
            let (child, count) = match &event.kind {
                EventKind::Loop { trips } => {
                    let body = self.block(index + 1..event.subtree_end)?;
                    let count = usize::try_from(*trips)
                        .ok()
                        .and_then(|trips| body.len.checked_mul(trips))
                        .ok_or(TOO_LONG)?;
                    (Some(Arc::new(body)), count)
                }
                EventKind::Call { callee, .. } => {
                    let body = self.definition(callee)?;
                    let count = body.len;
                    (Some(body), count)
                }
                EventKind::Timed { .. } => (None, 1),
            };
            if count > 0 {
                block.entries.push(Entry {
                    offset: block.len,
                    event: index,
                    child,
                });
                block.len = block.len.checked_add(count).ok_or(TOO_LONG)?;
            }
            index = event.subtree_end;
        }
        Ok(block)
    }

    fn definition(&mut self, name: &'a str) -> Result<Arc<Block>, Error> {
        if let Some(block) = self.blocks.get(name) {
            return block.clone().ok_or(Error::InvalidNativeOutput {
                operation: "read scheduled events",
                reason: "recursive pulse definition",
            });
        }
        let range = self
            .definitions
            .get(name)
            .cloned()
            .ok_or(Error::InvalidNativeOutput {
                operation: "read scheduled events",
                reason: "missing called pulse definition",
            })?;
        self.blocks.insert(name, None);
        let block = Arc::new(self.block(range)?);
        self.blocks.insert(name, Some(Arc::clone(&block)));
        Ok(block)
    }
}

const TOO_LONG: Error = Error::InvalidNativeOutput {
    operation: "read scheduled events",
    reason: "expanded event count cannot be represented on this platform",
};

fn resolve(lines: &[i64], line: i64) -> i64 {
    usize::try_from(line)
        .ok()
        .and_then(|line| lines.get(line).copied())
        .unwrap_or(-1)
}

fn shifted_start(event: &Event, base: Option<i64>, rounds: &[usize]) -> Option<i64> {
    let start = i128::from(base?) + i128::from(event.start_cycles?);
    let shifted = rounds
        .iter()
        .zip(&event.shifts)
        .try_fold(start, |start, (&round, shift)| {
            let increment = i128::from(shift.unwrap_or_default()) * round as i128;
            start.checked_add(increment)
        })?;
    i64::try_from(shifted).ok()
}
