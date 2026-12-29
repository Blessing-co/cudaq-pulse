// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use super::{Event, Program, UnrollError, array};
use crate::export::LineRole;

pub(super) struct FlatLines {
    pub(super) rows: Vec<Value>,
    pub(super) shared: bool,
    carriers: BTreeMap<usize, i64>,
    handles: BTreeMap<(usize, i64), usize>,
    sync_groups: BTreeMap<usize, Vec<usize>>,
}

impl FlatLines {
    pub(super) fn new(decoded: &Program, program: &Value) -> Result<Self, UnrollError> {
        let wire = array(&program["lines"])?;
        if decoded.lines.len() != wire.len() {
            return Err(UnrollError::Invalid(
                "decoded lines differ from their document",
            ));
        }
        let shared = decoded
            .lines
            .iter()
            .any(|line| line.max_concurrent_tones.is_some());
        let mut played = BTreeSet::new();
        if shared {
            collect_played(&decoded.events, &mut played);
            for item in program["frame_state"]
                .as_array()
                .into_iter()
                .flatten()
                .chain(
                    program["runtime_tones"]
                        .as_object()
                        .into_iter()
                        .flat_map(|tones| tones.values()),
                )
            {
                if let (Some(line), Some(qudit)) =
                    (line_id(&item["line"]), item["qudits"][0].as_i64())
                {
                    played.insert((line, qudit));
                }
            }
        }

        let mut lines = Self {
            rows: Vec::new(),
            shared,
            carriers: BTreeMap::new(),
            handles: BTreeMap::new(),
            sync_groups: BTreeMap::new(),
        };
        for (line, wire) in decoded.lines.iter().zip(wire) {
            if line.role == LineRole::Coupling || wire.get("broadcast").is_some() {
                return Err(UnrollError::Unsupported("broadcast or coupling lines"));
            }
            let Some(&first) = line.qudits.first() else {
                return Err(UnrollError::Invalid("physical line has no carrier"));
            };
            if line.max_concurrent_tones.is_none() && line.qudits.len() != 1 {
                return Err(UnrollError::Invalid(
                    "unshared physical line has multiple carriers",
                ));
            }
            if lines.carriers.insert(line.line, first).is_some() {
                return Err(UnrollError::Invalid("physical line index is repeated"));
            }
            let mut qudits = line
                .qudits
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, qudit)| {
                    line.max_concurrent_tones.is_none() || played.contains(&(line.line, qudit))
                })
                .peekable();
            let fallback = qudits.peek().is_none().then_some((0, first));
            let mut group = Vec::new();
            for (position, qudit) in fallback.into_iter().chain(qudits) {
                let index = if shared { lines.rows.len() } else { line.line };
                let mut row = json!({
                    "line": index, "role": wire["role"], "qudit": qudit,
                });
                if let Some(tones) = line.max_concurrent_tones {
                    row["qudits"] = json!(line.qudits);
                    row["max_concurrent_tones"] = json!(tones);
                }
                if let Some(frequencies) = wire.get("native_frequencies_hz") {
                    row["native_frequency_hz"] = frequencies
                        .get(position)
                        .ok_or(UnrollError::Invalid(
                            "physical line is missing a native frequency",
                        ))?
                        .clone();
                }
                if lines.handles.insert((line.line, qudit), index).is_some() {
                    return Err(UnrollError::Invalid("physical line repeats a carrier"));
                }
                group.push(index);
                lines.rows.push(row);
            }
            lines.sync_groups.insert(line.line, group);
        }
        Ok(lines)
    }

    pub(super) fn event(
        &self,
        line: usize,
        requested: Option<i64>,
    ) -> Result<(usize, i64), UnrollError> {
        let first = self
            .carriers
            .get(&line)
            .copied()
            .ok_or(UnrollError::Invalid("unknown event line"))?;
        let qudit = requested.unwrap_or(first);
        let handle = self
            .handles
            .get(&(line, qudit))
            .copied()
            .ok_or(UnrollError::Invalid(
                "event carrier has no handle on its physical line",
            ))?;
        Ok((handle, qudit))
    }

    pub(super) fn remap_frames(&self, frames: &mut Value) -> Result<(), UnrollError> {
        match frames {
            Value::Array(frames) => {
                for frame in frames {
                    self.remap_frame(frame)?;
                }
            }
            Value::Object(tones) => {
                for tone in tones.values_mut() {
                    self.remap_frame(tone)?;
                }
            }
            _ => return Err(UnrollError::Invalid("invalid frame or tone table")),
        }
        Ok(())
    }

    fn remap_frame(&self, item: &mut Value) -> Result<(), UnrollError> {
        let Some(line) = line_id(&item["line"]) else {
            return Ok(());
        };
        if let Some(carriers) = item.get("qudits") {
            let carrier = carriers[0]
                .as_i64()
                .ok_or(UnrollError::Invalid("frame has no physical carrier"))?;
            let (handle, _) = self.event(line, Some(carrier))?;
            item["line"] = json!(handle);
            item.as_object_mut()
                .expect("frame with fields is a mapping")
                .remove("qudits");
        } else if let Some(first) = self.sync_groups.get(&line).and_then(|group| group.first()) {
            item["line"] = json!(first);
        }
        Ok(())
    }

    pub(super) fn segments(
        &self,
        segments: &Value,
        events: &[Value],
    ) -> Result<Value, UnrollError> {
        let barriers = events
            .iter()
            .filter(|event| {
                (event["kind"] == "wait" && event.get("length").is_some())
                    || (event["kind"] == "answer" && event["wait"] == "blocking")
            })
            .collect::<Vec<_>>();
        let rows = array(segments)?
            .iter()
            .map(|segment| {
                let mut row = segment.clone();
                if segment["opened_by"] == "wait"
                    && let Some(group) =
                        line_id(&segment["line"]).and_then(|line| self.sync_groups.get(&line))
                {
                    let handle = line_id(&segment["index"])
                        .and_then(|id| id.checked_sub(1))
                        .and_then(|id| barriers.get(id))
                        .and_then(|barrier| line_id(&barrier["line"]))
                        .filter(|handle| group.contains(handle))
                        .or_else(|| group.first().copied())
                        .ok_or(UnrollError::Invalid("timing segment has no line handle"))?;
                    row["line"] = json!(handle);
                }
                Ok(row)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Value::Array(rows))
    }

    pub(super) fn sync(&self, lines: &[usize]) -> Result<Vec<usize>, UnrollError> {
        let mut handles = Vec::new();
        for line in lines {
            handles.extend(
                self.sync_groups
                    .get(line)
                    .ok_or(UnrollError::Invalid("sync references an unknown line"))?,
            );
        }
        Ok(handles)
    }
}

fn collect_played(events: &[Event], played: &mut BTreeSet<(usize, i64)>) {
    for event in events {
        if let Some(line) = event.line
            && let Some(&qudit) = event.qudits.first()
        {
            played.insert((line, qudit));
        }
        collect_played(&event.body, played);
    }
}

fn line_id(value: &Value) -> Option<usize> {
    value.as_u64().and_then(|id| usize::try_from(id).ok())
}
