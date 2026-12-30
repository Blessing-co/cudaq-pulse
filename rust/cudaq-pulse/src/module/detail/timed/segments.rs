// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use super::{OPERATION, TimedEvent, invalid, optional_index};
use crate::{
    Error,
    module::{Buffer, TableStrings},
};
use cudaq_pulse_sys as sys;

#[derive(Debug, PartialEq)]
pub(crate) struct TimedBoundary {
    pub(crate) previous: i64,
    pub(crate) start: i64,
    pub(crate) shift: Option<i128>,
    pub(crate) kind: String,
    pub(crate) line_or_link: i64,
}

#[derive(Debug, PartialEq)]
pub(crate) struct TimedSkip {
    pub(crate) first: i64,
    pub(crate) step: i64,
    pub(crate) copies: i64,
    pub(crate) end: i64,
}

#[derive(Debug, PartialEq)]
pub(crate) struct TimedSegments {
    pub(crate) boundaries: BTreeMap<i64, TimedBoundary>,
    pub(crate) skips: Vec<TimedSkip>,
}

pub(super) fn copy(
    raw: &sys::cqp_detail_table,
    storage: &Buffer,
    strings: &TableStrings<'_>,
    events: &[TimedEvent],
) -> Result<TimedSegments, Error> {
    // SAFETY: These columns belong to the timed-detail buffer and its requested prefix.
    let (boundaries, skips) = unsafe {
        (
            storage.column(
                raw.segment_boundaries,
                raw.segment_boundary_count,
                OPERATION,
            )?,
            storage.column(
                raw.timed_segment_skips,
                raw.timed_segment_skip_count,
                OPERATION,
            )?,
        )
    };
    copy_rows(boundaries, skips, strings, events)
}

fn copy_rows(
    boundaries: &[sys::cqp_segment],
    skipped: &[sys::cqp_detail_timed_segment_skip],
    strings: &TableStrings<'_>,
    events: &[TimedEvent],
) -> Result<TimedSegments, Error> {
    let mut retained = BTreeMap::new();
    let mut skips = Vec::with_capacity(skipped.len());
    let mut skipped = skipped.iter().peekable();
    let mut next = 1_i64;
    for before in 0..=boundaries.len() {
        while let Some(row) = skipped.next_if(|row| row.boundaries_before == before) {
            if row.first_segment != next || row.segments_per_copy < 0 || row.copies < 1 {
                return Err(invalid("invalid timed segment skip"));
            }
            let end = row
                .segments_per_copy
                .checked_mul(row.copies)
                .and_then(|count| next.checked_add(count))
                .ok_or_else(|| invalid("timed segment skip overflows"))?;
            skips.push(TimedSkip {
                first: next,
                step: row.segments_per_copy,
                copies: row.copies,
                end,
            });
            next = end;
        }
        let Some(row) = boundaries.get(before) else {
            break;
        };
        let kind = strings.get(row.kind)?;
        if !matches!(kind, "wait" | "answer")
            || row.lowest < 0
            || (row.highest != -1 && row.highest < row.lowest)
            || !(0..next).contains(&row.previous)
        {
            return Err(invalid("invalid timed segment boundary"));
        }
        let start = row
            .start
            .checked_add(row.lowest)
            .ok_or_else(|| invalid("timed boundary start overflows"))?;
        retained.insert(
            next,
            TimedBoundary {
                previous: row.previous,
                start,
                shift: optional_index(row.highest).map(|high| i128::from(high - row.lowest)),
                kind: kind.into(),
                line_or_link: row.line_or_link,
            },
        );
        next = next
            .checked_add(1)
            .ok_or_else(|| invalid("timed segment number overflows"))?;
    }
    if skipped.next().is_some()
        || events
            .iter()
            .any(|event| !(0..next).contains(&event.segment))
    {
        return Err(invalid(
            "timed segment reference outside the boundary sequence",
        ));
    }
    Ok(TimedSegments {
        boundaries: retained,
        skips,
    })
}
