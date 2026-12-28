// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cmp::Reverse, collections::BTreeSet, mem, ops::Range};

use super::{
    DetailCondition, DetailLine, copy_condition, independent_timelines, invalid, optional_index,
    section,
};
use crate::{
    Error,
    module::{Buffer, Module},
};
use cudaq_pulse_sys as sys;

pub(in crate::module) mod retry;
mod segments;
pub(crate) use segments::TimedSegments;

const OPERATION: &str = "read timed controller detail";

#[derive(Debug, PartialEq)]
pub(crate) struct TimedDetail {
    clock_ghz: f64,
    pub(crate) lines: Vec<DetailLine>,
    // The index is the original walk ordinal, including syncs and calls.
    pub(crate) events: Vec<TimedEvent>,
    pub(crate) repeats: Vec<TimedRepeat>,
    pub(crate) segments: Option<TimedSegments>,
}

#[derive(Debug, PartialEq)]
pub(crate) struct TimedEvent {
    pub(crate) kind: String,
    pub(crate) line: Option<i64>,
    pub(in crate::module) qudit: Option<i64>,
    pub(crate) timing: Timing,
    iteration: Vec<i64>,
    frequency_hz: Option<f64>,
    phase: Option<f64>,
    pub(crate) conditions: Vec<DetailCondition>,
    joined: Vec<i64>,
    refs: Vec<i64>,
    callee: String,
    wait_mode: String,
    timeout: Option<f64>,
    pub(crate) segment: i64,
}

#[derive(Debug, PartialEq)]
pub(crate) struct Timing {
    pub(crate) start: Option<i64>,
    duration: Option<i64>,
    pub(crate) end: Option<i64>,
}

impl Timing {
    fn copy(present: u8, start: i64, duration: i64, end: i64) -> Result<Self, Error> {
        let timing = Self {
            start: (present & 1 != 0).then_some(start),
            duration: (present & 2 != 0).then_some(duration),
            end: (present & 4 != 0).then_some(end),
        };
        let expected_end = timing
            .start
            .zip(timing.duration)
            .map(|(start, duration)| {
                start
                    .checked_add(duration)
                    .ok_or_else(|| invalid("timed event end overflows"))
            })
            .transpose()?;
        if present & !7 != 0 || timing.end != expected_end {
            return Err(invalid("invalid timed event validity bits or end"));
        }
        Ok(timing)
    }
}

#[derive(Debug, PartialEq)]
pub(crate) struct TimedRepeat {
    pub(crate) range: Range<usize>,
    pub(crate) copies: i64,
    pub(crate) period_cycles: Option<i64>,
    pub(crate) iteration_depth: usize,
    first_branch: i64,
    branch_stride: i64,
    line_periods: Vec<TimedLinePeriod>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PeriodTarget {
    Line(usize),
    Call(usize),
}

#[derive(Debug, PartialEq)]
struct TimedLinePeriod {
    target: PeriodTarget,
    cycles: i64,
}

impl TimedRepeat {
    pub(in crate::module) fn period_on(&self, line: usize) -> i64 {
        self.period_cycles.unwrap_or_else(|| {
            self.line_periods
                .iter()
                .find(|row| row.target == PeriodTarget::Line(line))
                .map_or(0, |row| row.cycles)
        })
    }
}

impl Module {
    pub(in crate::module) fn shared_sliding_preview(&self) -> Result<TimedDetail, Error> {
        self.timed_detail_with_segments(TimedSummary::LinePeriods, true)
    }

    pub(crate) fn has_bounded_sliding_lanes(
        &self,
        limits: [Option<i64>; 2],
    ) -> Result<bool, Error> {
        let summary = self.timed_detail(TimedSummary::LinePeriods)?;
        let include = limits.map(|limit| limit.is_some());
        for (included, kind) in include.into_iter().zip(["drive", "readout"]) {
            if included
                && summary.events.iter().any(|event| {
                    event.kind == kind && (event.timing.end.is_none() || event.line.is_none())
                })
            {
                return Ok(false);
            }
        }
        Ok(summary.sliding_lanes(include) && fits_sliding_budget(&summary.repeats))
    }

    pub(crate) fn has_sliding_lane_timing(&self) -> Result<bool, Error> {
        let summary = self.timed_detail(TimedSummary::LinePeriods)?;
        Ok(summary.sliding_lanes([true, true]))
    }

    fn timed_detail(&self, summary: TimedSummary) -> Result<TimedDetail, Error> {
        self.timed_detail_with_segments(summary, false)
    }

    fn timed_detail_with_segments(
        &self,
        summary: TimedSummary,
        segments: bool,
    ) -> Result<TimedDetail, Error> {
        let flags = sys::CQP_DETAIL_TIMED_CHECK
            | match summary {
                TimedSummary::Full => 0,
                TimedSummary::CommonPeriod => sys::CQP_DETAIL_TIMED_REPEATS,
                TimedSummary::LinePeriods => {
                    sys::CQP_DETAIL_TIMED_REPEATS | sys::CQP_DETAIL_TIMED_LINE_PERIODS
                }
            }
            | if segments {
                sys::CQP_DETAIL_TIMED_SEGMENTS
            } else {
                0
            };
        let (raw, storage) = self.native_detail(flags)?;
        copy_timed_detail(&raw, &storage, summary, segments)
    }
}

impl TimedDetail {
    fn sliding_lanes(&self, include: [bool; 2]) -> bool {
        include
            .into_iter()
            .zip(["drive", "readout"])
            .any(|(included, kind)| {
                included
                    && independent_timelines(
                        self.lines.len(),
                        self.events
                            .iter()
                            .filter(|event| event.kind == kind)
                            .map(|event| {
                                let line = usize::try_from(event.line?).ok()?;
                                Some((line, event.segment))
                            }),
                    )
            })
    }
}

fn fits_sliding_budget(repeats: &[TimedRepeat]) -> bool {
    const MAX_WALKED_COPIES: u64 = 1 << 20;
    let mut ordered: Vec<_> = repeats
        .iter()
        .filter(|repeat| !repeat.range.is_empty())
        .collect();
    ordered.sort_by_key(|repeat| (repeat.range.start, Reverse(repeat.range.end)));
    let mut ancestors: Vec<(usize, u64)> = Vec::new();
    let mut total = 0_u64;
    for repeat in ordered {
        while ancestors
            .last()
            .is_some_and(|&(end, _)| end <= repeat.range.start)
        {
            ancestors.pop();
        }
        let copies = ancestors
            .last()
            .map_or(1, |&(_, copies)| copies)
            .saturating_mul(repeat.copies as u64);
        total = total.saturating_add(copies);
        if total > MAX_WALKED_COPIES {
            return false;
        }
        ancestors.push((repeat.range.end, copies));
    }
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TimedSummary {
    Full,
    CommonPeriod,
    LinePeriods,
}

fn copy_timed_detail(
    raw: &sys::cqp_detail_table,
    storage: &Buffer,
    summary: TimedSummary,
    with_segments: bool,
) -> Result<TimedDetail, Error> {
    if raw.size < mem::size_of::<sys::cqp_detail_table>() {
        return Err(invalid("timed detail result is too small"));
    }
    if (summary == TimedSummary::Full && raw.timed_repeat_count != 0)
        || (summary != TimedSummary::LinePeriods && raw.timed_line_period_count != 0)
    {
        return Err(invalid("unexpected timed repeat columns"));
    }
    // SAFETY: The ABI supplies typed columns in this allocation on success.
    let (strings, lines, integers, conditions, repeats, periods) = unsafe {
        (
            storage.table_strings(raw.strings, OPERATION)?,
            storage.column(raw.lines, raw.line_count, OPERATION)?,
            storage.column(raw.integers.data, raw.integers.size, OPERATION)?,
            storage.column(raw.condition_rows, raw.condition_count, OPERATION)?,
            storage.column(raw.timed_repeats, raw.timed_repeat_count, OPERATION)?,
            storage.column(
                raw.timed_line_periods,
                raw.timed_line_period_count,
                OPERATION,
            )?,
        )
    };
    let lines = lines
        .iter()
        .map(|line| {
            Ok(DetailLine {
                role: strings.get(line.role)?.to_owned(),
                qudit: optional_index(line.qudit),
                slot: optional_index(line.slot),
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    // SAFETY: The ABI supplies one row per original event in each column.
    let (
        kinds,
        event_lines,
        qudits,
        present,
        starts,
        durations,
        ends,
        iterations,
        frequencies,
        phases,
        event_conditions,
        joined,
        refs,
        callees,
        wait_modes,
        timeouts,
        segments,
    ) = unsafe {
        (
            storage.column(raw.kinds, raw.count, OPERATION)?,
            storage.column(raw.event_lines, raw.count, OPERATION)?,
            storage.column(raw.qudits, raw.count, OPERATION)?,
            storage.column(raw.present, raw.count, OPERATION)?,
            storage.column(raw.starts, raw.count, OPERATION)?,
            storage.column(raw.durations, raw.count, OPERATION)?,
            storage.column(raw.ends, raw.count, OPERATION)?,
            storage.column(raw.iterations, raw.count, OPERATION)?,
            storage.column(raw.frequencies_hz, raw.count, OPERATION)?,
            storage.column(raw.phases, raw.count, OPERATION)?,
            storage.column(raw.conditions, raw.count, OPERATION)?,
            storage.column(raw.joined, raw.count, OPERATION)?,
            storage.column(raw.refs, raw.count, OPERATION)?,
            storage.column(raw.callees, raw.count, OPERATION)?,
            storage.column(raw.wait_modes, raw.count, OPERATION)?,
            storage.column(raw.timeouts, raw.count, OPERATION)?,
            storage.column(raw.segments, raw.count, OPERATION)?,
        )
    };
    let mut events = Vec::with_capacity(raw.count);
    for index in 0..raw.count {
        let kind = strings.get(kinds[index])?;
        let line = event_lines[index];
        let joined = section(integers, joined[index])?;
        if (!matches!(kind, "submit" | "answer") && !valid_line(line, lines.len()))
            || joined.iter().any(|&line| !valid_line(line, lines.len()))
        {
            return Err(invalid("timed event line outside the detail table"));
        }
        let refs = section(integers, refs[index])?;
        validate_event_refs(refs, index)?;
        let mut copied_conditions = Vec::new();
        for row in section(conditions, event_conditions[index])? {
            if row.branch < 0 || !matches!(row.arm, 0 | 1) {
                return Err(invalid("invalid timed event branch"));
            }
            let condition = copy_condition(row, &strings, integers, 0)?;
            validate_event_refs(&condition.readouts, index)?;
            validate_event_refs(&condition.answers, index)?;
            copied_conditions.push(condition);
        }
        events.push(TimedEvent {
            kind: kind.to_owned(),
            line: optional_index(line),
            qudit: optional_index(qudits[index]),
            timing: Timing::copy(present[index], starts[index], durations[index], ends[index])?,
            iteration: section(integers, iterations[index])?.to_vec(),
            frequency_hz: (!frequencies[index].is_nan()).then_some(frequencies[index]),
            phase: (!phases[index].is_nan()).then_some(phases[index]),
            conditions: copied_conditions,
            joined: joined.to_vec(),
            refs: refs.to_vec(),
            callee: strings.get(callees[index])?.to_owned(),
            wait_mode: strings.get(wait_modes[index])?.to_owned(),
            timeout: (!timeouts[index].is_nan()).then_some(timeouts[index]),
            segment: segments[index],
        });
    }
    let repeats = copy_repeats(repeats, periods, &events, lines.len())?;
    let segments = with_segments
        .then(|| segments::copy(raw, storage, &strings, &events))
        .transpose()?;
    Ok(TimedDetail {
        clock_ghz: raw.clock_ghz,
        lines,
        events,
        repeats,
        segments,
    })
}

fn valid_line(line: i64, lines: usize) -> bool {
    line == -1 || usize::try_from(line).is_ok_and(|line| line < lines)
}

fn validate_event_refs(refs: &[i64], event: usize) -> Result<(), Error> {
    if refs
        .iter()
        .any(|&index| !usize::try_from(index).is_ok_and(|index| index < event))
    {
        return Err(invalid(
            "timed event reference must precede the current event",
        ));
    }
    Ok(())
}

fn copy_repeats(
    repeats: &[sys::cqp_detail_timed_repeat],
    periods: &[sys::cqp_detail_timed_line_period],
    events: &[TimedEvent],
    line_count: usize,
) -> Result<Vec<TimedRepeat>, Error> {
    let mut copied = Vec::with_capacity(repeats.len());
    let mut next_period = 0;
    for row in repeats {
        let range = row.begin..row.end;
        let body = events
            .get(range.clone())
            .ok_or_else(|| invalid("timed repeat outside the event table"))?;
        let iteration_depth = usize::try_from(row.iteration_depth)
            .map_err(|_| invalid("invalid timed repeat iteration depth"))?;
        if row.copies < 1
            || row.first_branch < 0
            || row.branch_stride < 0
            || row
                .branch_stride
                .checked_mul(row.copies)
                .and_then(|stride| row.first_branch.checked_add(stride))
                .is_none()
            || body
                .first()
                .is_some_and(|event| iteration_depth >= event.iteration.len())
        {
            return Err(invalid("invalid timed repeat metadata"));
        }
        if row.line_periods.begin != next_period
            || row.period_cycles < -1
            || (row.period_cycles == -1) != (row.line_periods.count != 0)
        {
            return Err(invalid("invalid timed repeat period range"));
        }
        let rows = section(periods, row.line_periods)?;
        next_period += rows.len();
        let mut seen = BTreeSet::new();
        let mut line_periods = Vec::with_capacity(rows.len());
        for period in rows {
            let target = if period.event == usize::MAX {
                let line = usize::try_from(period.line)
                    .ok()
                    .filter(|&line| line < line_count);
                PeriodTarget::Line(
                    line.ok_or_else(|| invalid("timed period line outside the detail table"))?,
                )
            } else {
                if period.line != -1
                    || !range.contains(&period.event)
                    || !matches!(events[period.event].kind.as_str(), "submit" | "answer")
                {
                    return Err(invalid(
                        "timed period does not point to a call in its repeat",
                    ));
                }
                PeriodTarget::Call(period.event)
            };
            if !seen.insert(target) || period.cycles.checked_mul(row.copies - 1).is_none() {
                return Err(invalid("duplicate or overflowing timed line period"));
            }
            line_periods.push(TimedLinePeriod {
                target,
                cycles: period.cycles,
            });
        }
        let period_cycles = optional_index(row.period_cycles);
        if period_cycles.is_some_and(|period| period.checked_mul(row.copies - 1).is_none()) {
            return Err(invalid("timed repeat period overflows"));
        }
        copied.push(TimedRepeat {
            range,
            copies: row.copies,
            period_cycles,
            iteration_depth,
            first_branch: row.first_branch,
            branch_stride: row.branch_stride,
            line_periods,
        });
    }
    if next_period != periods.len() {
        return Err(invalid("orphaned timed line period"));
    }
    validate_nesting(&copied)?;
    Ok(copied)
}

fn validate_nesting(repeats: &[TimedRepeat]) -> Result<(), Error> {
    // The walker reports rows in completion order. Check containment in
    // event order while retaining completion order in the returned records.
    let mut ordered: Vec<_> = repeats
        .iter()
        .filter(|repeat| !repeat.range.is_empty())
        .collect();
    ordered.sort_by_key(|repeat| (repeat.range.start, Reverse(repeat.range.end)));
    let mut ends = Vec::new();
    for repeat in ordered {
        while ends.last().is_some_and(|&end| end <= repeat.range.start) {
            ends.pop();
        }
        if ends.last().is_some_and(|&end| end < repeat.range.end) {
            return Err(invalid("timed repeat ranges cross"));
        }
        ends.push(repeat.range.end);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ReadOptions, ScheduleOptions};

    #[test]
    fn owns_the_complete_event_table() {
        let detail = {
            let ir = br#"module attributes {pulse.qudit_count = 1 : i64} {
                func.func @main() {
                    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
                    %d, %t = pulse.get_drive_line %q {frequency_hz = 5.0e9 : f64} :
                        (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
                    %r, %rt = pulse.get_readout_line %q {frequency_hz = 7.0e9 : f64} :
                        (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
                    %synced:2 = pulse.sync %d, %r : !pulse.drive_line, !pulse.readout_line
                        -> !pulse.drive_line, !pulse.readout_line
                    %length = arith.constant 8 : i64
                    %amp = arith.constant 0.1 : f64
                    %zero = arith.constant 0.0 : f64
                    %wave = pulse.square %length, %amp, %zero : i64, f64, f64 -> !pulse.waveform
                    %next, %tone = pulse.drive %synced#0, %wave, %t :
                        !pulse.drive_line, !pulse.waveform, !pulse.tone
                        -> !pulse.drive_line, !pulse.tone
                    return
                }
            }"#;
            let module = Module::read(ir, &ReadOptions::default()).unwrap();
            module.schedule(&ScheduleOptions::default()).unwrap();
            let detail = module.timed_detail(TimedSummary::LinePeriods).unwrap();
            assert_eq!(
                detail,
                module.timed_detail(TimedSummary::CommonPeriod).unwrap()
            );
            assert_eq!(detail, module.timed_detail(TimedSummary::Full).unwrap());
            detail
        };
        assert_eq!(detail.lines[0].role, "drive");
        assert_eq!(detail.events[0].kind, "sync");
        assert_eq!(detail.events[0].joined, [0, 1]);
        assert_eq!(detail.events[1].kind, "drive");
        assert_eq!(detail.events[1].timing.duration, Some(8));
        assert_eq!(detail.events[1].timing.end, Some(8));
        assert!(detail.repeats.is_empty());
    }

    #[test]
    fn a_branch_can_keep_two_periods_until_the_common_period_retry() {
        let module = Module::read(
            include_bytes!(
                "../../../../../tests/parity/fixtures/shared_line_different_periods.mlir"
            ),
            &ReadOptions::default(),
        )
        .unwrap();
        let first = module.timed_detail(TimedSummary::LinePeriods).unwrap();
        let [repeat] = first.repeats.as_slice() else {
            panic!("expected one summarized repeat: {:?}", first.repeats);
        };
        assert_eq!(repeat.copies, 998);
        assert!(repeat.period_cycles.is_none());
        let mut periods: Vec<_> = repeat
            .range
            .clone()
            .map(|index| {
                let event = &first.events[index];
                assert_eq!(event.kind, "readout");
                assert_eq!(event.conditions.len(), 1);
                assert!(event.conditions[0].arm);
                (
                    event.qudit.unwrap(),
                    repeat.period_on(event.line.unwrap() as usize),
                )
            })
            .collect();
        periods.sort_unstable();
        assert_eq!(periods, [(0, 100), (2, 160)]);
        let common = module.timed_detail(TimedSummary::CommonPeriod).unwrap();
        assert!(common.repeats.is_empty());
        assert_eq!(common, module.timed_detail(TimedSummary::Full).unwrap());
        let regular = module.summary_detail(false, true).unwrap();
        let (bounded, _) = module.bounded_timing_replay().unwrap();
        assert_eq!(bounded.pulses.len(), regular.pulses.len());
        for (bounded, regular) in bounded.pulses.iter().zip(&regular.pulses) {
            assert_eq!(bounded.kind, regular.kind);
            assert_eq!(bounded.index, regular.index);
            assert_eq!(bounded.line, regular.line);
            assert_eq!(bounded.qudit, regular.qudit);
            assert_eq!(bounded.iteration, regular.iteration);
            assert_eq!(bounded.conditions, regular.conditions);
            assert_eq!(bounded.start_cycles, regular.start_cycles);
            assert_eq!(bounded.duration_cycles, regular.duration_cycles);
        }
    }

    #[test]
    fn three_million_rolled_waits_keep_compact_native_segments() {
        use crate::compiler::{RolledSharedTones, rolled_shared_tone_violation};

        let module = Module::read(
            include_bytes!(
                "../../../../../tests/parity/fixtures/shared_sliding_three_million.mlir"
            ),
            &ReadOptions::default(),
        )
        .unwrap();
        let preview = module.shared_sliding_preview().unwrap();
        drop(module);
        assert_eq!(preview.events.len(), 14);
        assert!(!fits_sliding_budget(&preview.repeats));
        let metadata = preview.segments.as_ref().unwrap();
        assert_eq!(
            metadata.boundaries.keys().copied().collect::<Vec<_>>(),
            [1, 2, 3]
        );
        let [skip] = &metadata.skips[..] else {
            panic!("expected one segment skip")
        };
        assert_eq!((skip.first, skip.step, skip.copies), (4, 1, 2_999_997));

        let pulses: Vec<_> = preview
            .events
            .iter()
            .enumerate()
            .filter_map(|(index, event)| (event.kind == "readout").then_some(index))
            .collect();
        let label = "the readout line of qudits 0..1 (controllers[0].readout_lines[0])";
        let RolledSharedTones::Counted(Some(violation)) =
            rolled_shared_tone_violation(&preview, &pulses, label, 1).unwrap()
        else {
            panic!("the summary should report the violation without replay");
        };
        assert!(
            violation.contains("can play 2 tones at once from cycle 9000"),
            "{violation}"
        );
        assert!(violation.contains("2999996 more such waits"), "{violation}");
        assert!(matches!(
            rolled_shared_tone_violation(&preview, &pulses, label, 2).unwrap(),
            RolledSharedTones::Counted(None)
        ));
    }

    #[test]
    fn compact_declines_refuse_replay_above_the_exact_copy_budget() {
        let module = Module::read(
            include_bytes!(
                "../../../../../tests/parity/fixtures/shared_sliding_three_million.mlir"
            ),
            &ReadOptions::default(),
        )
        .unwrap();
        for scope in [retry::CheckScope::Explicit, retry::CheckScope::Configured] {
            for different_periods in [false, true] {
                let mut first = module.shared_sliding_preview().unwrap();
                if different_periods {
                    first.repeats[0].period_cycles = None;
                }
                let error = retry::replay_shared_lines(&module, scope, first)
                    .unwrap_err()
                    .into_controller_error();
                assert_eq!(error.kind(), crate::ErrorKind::Unsupported);
                assert!(
                    error
                        .to_string()
                        .contains("would play 2999998 copies of rolled loops one by one"),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn rejects_invalid_event_and_repeat_metadata() {
        assert!(Timing::copy(8, 0, 0, 0).is_err());
        assert!(Timing::copy(7, i64::MAX, 1, 0).is_err());
        assert!(Timing::copy(3, 0, 8, 0).is_err());
        assert!(validate_event_refs(&[1], 1).is_err());

        let event = |kind: &str| TimedEvent {
            kind: kind.to_owned(),
            line: None,
            qudit: None,
            timing: Timing::copy(0, 0, 0, 0).unwrap(),
            iteration: vec![2],
            frequency_hz: None,
            phase: None,
            conditions: Vec::new(),
            joined: Vec::new(),
            refs: Vec::new(),
            callee: String::new(),
            wait_mode: String::new(),
            timeout: None,
            segment: 0,
        };
        let events = [event("submit"), event("drive"), event("answer")];
        let repeat = sys::cqp_detail_timed_repeat {
            begin: 0,
            end: 2,
            copies: 64,
            period_cycles: -1,
            iteration_depth: 0,
            first_branch: 1,
            branch_stride: 2,
            line_periods: sys::cqp_walk_range { begin: 0, count: 1 },
        };
        let period = sys::cqp_detail_timed_line_period {
            cycles: 8,
            event: 0,
            line: -1,
        };
        let data = copy_repeats(&[repeat], &[period], &events, 1).unwrap();
        assert_eq!(data[0].range, 0..2);
        assert_eq!(data[0].line_periods[0].target, PeriodTarget::Call(0));

        assert!(copy_repeats(&[repeat], &[], &events, 1).is_err());
        for invalid_period in [
            sys::cqp_detail_timed_line_period { event: 1, ..period },
            sys::cqp_detail_timed_line_period { event: 2, ..period },
            sys::cqp_detail_timed_line_period { line: 0, ..period },
            sys::cqp_detail_timed_line_period {
                event: usize::MAX,
                line: 1,
                ..period
            },
            sys::cqp_detail_timed_line_period {
                cycles: i64::MAX,
                ..period
            },
        ] {
            assert!(copy_repeats(&[repeat], &[invalid_period], &events, 1).is_err());
        }
        let common = sys::cqp_detail_timed_repeat {
            period_cycles: 8,
            line_periods: sys::cqp_walk_range { begin: 0, count: 0 },
            ..repeat
        };
        let crossing = sys::cqp_detail_timed_repeat {
            begin: 1,
            end: 3,
            ..common
        };
        assert!(copy_repeats(&[common, crossing], &[], &events, 1).is_err());
        let bad_branch = sys::cqp_detail_timed_repeat {
            branch_stride: i64::MAX,
            ..common
        };
        assert!(copy_repeats(&[bad_branch], &[], &events, 1).is_err());
    }
}
