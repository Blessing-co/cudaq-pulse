// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cmp::Reverse, fmt};

use num_bigint::BigUint;

use super::{Module, TimedDetail, TimedRepeat, TimedSummary};
use crate::{Detail, Error, ErrorKind, Segment};

pub(in crate::module) const MAX_WALKED_COPIES: u64 = 1 << 20;

#[derive(Debug, Default, PartialEq, Eq)]
struct WalkCounts {
    all: BigUint,
    line_specific: BigUint,
}

fn walked_copies(repeats: &[TimedRepeat]) -> WalkCounts {
    // Python's tree omits empty repeats and sorts outer ranges first.
    let mut ordered: Vec<_> = repeats
        .iter()
        .filter(|repeat| !repeat.range.is_empty())
        .collect();
    ordered.sort_by_key(|repeat| (repeat.range.start, Reverse(repeat.range.end)));

    let mut total = WalkCounts::default();
    let mut containing = Vec::<(usize, WalkCounts)>::new();
    let root = WalkCounts {
        all: BigUint::from(1_u64),
        line_specific: BigUint::from(1_u64),
    };
    for repeat in ordered {
        while containing
            .last()
            .is_some_and(|&(end, _)| end <= repeat.range.start)
        {
            containing.pop();
        }
        let parent = containing.last().map_or(&root, |(_, copies)| copies);
        // The reader validates a strictly positive signed native count.
        let copies = repeat.copies as u64;
        let all = &parent.all * copies;
        total.all += &all;
        let line_specific = if repeat.period_cycles.is_none() {
            let expanded = &parent.line_specific * copies;
            total.line_specific += &expanded;
            expanded
        } else {
            // A common-period repeat stays summarized in the first retry.
            parent.line_specific.clone()
        };
        containing.push((repeat.range.end, WalkCounts { all, line_specific }));
    }
    total
}

#[derive(Debug)]
pub(in crate::module) enum SummaryDecision<T> {
    Complete(T),
    NeedsWalk,
    // The compact evaluator does not cover this shape yet.
    Pending,
}

#[derive(Debug, PartialEq)]
pub(in crate::module) enum RetryResult<T, F> {
    Summary(T),
    Full(F),
    Pending,
}

#[derive(Debug)]
pub(in crate::module) enum RetryError {
    Native(Error),
    Budget(BigUint),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::module) enum CheckScope {
    Explicit,
    Configured,
}

impl fmt::Display for RetryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(error) => fmt::Display::fmt(error, f),
            Self::Budget(copies) => write!(
                f,
                "the controller check would play {copies} copies of rolled loops one by one, more \
                 than the {MAX_WALKED_COPIES} it plays: their events interleave with others on one line \
                 or depend on a readout before the loop, so they cannot be counted from one copy; \
                 give the loops fewer iterations"
            ),
        }
    }
}

impl From<Error> for RetryError {
    fn from(error: Error) -> Self {
        Self::Native(error)
    }
}

impl RetryError {
    pub(in crate::module) fn into_controller_error(self) -> Error {
        match self {
            Self::Native(error) => error,
            error @ Self::Budget(_) => Error::Diagnostic {
                kind: ErrorKind::Unsupported,
                message: error.to_string(),
                problems: Vec::new(),
            },
        }
    }
}

fn refuse_past_budget(copies: BigUint) -> Result<(), RetryError> {
    if copies > BigUint::from(MAX_WALKED_COPIES) {
        return Err(RetryError::Budget(copies));
    }
    Ok(())
}

pub(super) fn sliding_replay_budget(repeats: &[TimedRepeat]) -> Result<(), Error> {
    let copies = walked_copies(repeats).all;
    if copies <= BigUint::from(MAX_WALKED_COPIES) {
        return Ok(());
    }
    Err(Error::Diagnostic {
        kind: ErrorKind::Unsupported,
        message: format!(
            "the controller check would count {copies} copies of rolled loops one by one, more \
             than the {MAX_WALKED_COPIES} it plays: what follows a wait whose length is computed at \
             run time starts later in a run than it is placed, and the control system limits what \
             plays at once; sync the lines that play after such a wait, or give the loops fewer \
             iterations"
        ),
        problems: Vec::new(),
    })
}

fn retry_shared_lines<T, F>(
    scope: CheckScope,
    mut walk: impl FnMut(TimedSummary) -> Result<TimedDetail, Error>,
    mut summarize: impl FnMut(&TimedDetail) -> Result<SummaryDecision<T>, Error>,
    full: impl FnOnce() -> Result<F, Error>,
) -> Result<RetryResult<T, F>, RetryError> {
    let first = walk(TimedSummary::LinePeriods)?;
    if !first.repeats.is_empty() {
        match summarize(&first)? {
            SummaryDecision::Complete(result) => return Ok(RetryResult::Summary(result)),
            SummaryDecision::NeedsWalk => (),
            SummaryDecision::Pending => return Ok(RetryResult::Pending),
        }
    }

    let counts = walked_copies(&first.repeats);
    let mut every = counts.all;
    let has_line_periods = first
        .repeats
        .iter()
        .any(|repeat| repeat.period_cycles.is_none());
    drop(first);
    if has_line_periods {
        refuse_past_budget(counts.line_specific)?;
        let common = walk(TimedSummary::CommonPeriod)?;
        if !common.repeats.is_empty() {
            match summarize(&common)? {
                SummaryDecision::Complete(result) => return Ok(RetryResult::Summary(result)),
                SummaryDecision::NeedsWalk => (),
                SummaryDecision::Pending => return Ok(RetryResult::Pending),
            }
            // Configured compilation accounts for each summary pass it tried.
            if scope == CheckScope::Configured {
                every = every.max(walked_copies(&common.repeats).all);
            }
        }
    }

    refuse_past_budget(every)?;
    Ok(RetryResult::Full(full()?))
}

pub(in crate::module) fn module_retry<T>(
    module: &Module,
    scope: CheckScope,
    summarize: impl FnMut(&TimedDetail) -> Result<SummaryDecision<T>, Error>,
) -> Result<RetryResult<T, (Detail, Vec<Segment>)>, RetryError> {
    retry_module(module, scope, None, summarize)
}

pub(in crate::module) fn replay_shared_lines(
    module: &Module,
    scope: CheckScope,
    first: TimedDetail,
) -> Result<(Detail, Vec<Segment>), RetryError> {
    let RetryResult::Full(full) = retry_module(module, scope, Some(first), |_| {
        Ok(SummaryDecision::<()>::NeedsWalk)
    })?
    else {
        unreachable!("the caller has already requested replay");
    };
    Ok(full)
}

fn retry_module<T>(
    module: &Module,
    scope: CheckScope,
    mut first: Option<TimedDetail>,
    summarize: impl FnMut(&TimedDetail) -> Result<SummaryDecision<T>, Error>,
) -> Result<RetryResult<T, (Detail, Vec<Segment>)>, RetryError> {
    retry_shared_lines(
        scope,
        |summary| {
            if summary == TimedSummary::LinePeriods
                && let Some(first) = first.take()
            {
                return Ok(first);
            }
            module.timed_detail(summary)
        },
        summarize,
        // The final pass uses the regular unrolled controller walk with a native
        // event and round budget. Shared tone checks only read the timed rows.
        || module.bounded_timing_replay(),
    )
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, ops::Range};

    use super::*;

    fn repeat(range: Range<usize>, copies: i64, period_cycles: Option<i64>) -> TimedRepeat {
        TimedRepeat {
            range,
            copies,
            period_cycles,
            iteration_depth: 0,
            first_branch: 0,
            branch_stride: 0,
            line_periods: Vec::new(),
        }
    }

    fn counts(all: u64, line_specific: u64) -> WalkCounts {
        WalkCounts {
            all: BigUint::from(all),
            line_specific: BigUint::from(line_specific),
        }
    }

    fn summary(repeats: Vec<TimedRepeat>) -> TimedDetail {
        TimedDetail {
            clock_ghz: 1.0,
            lines: Vec::new(),
            events: Vec::new(),
            repeats,
            segments: None,
        }
    }

    #[test]
    fn counts_enclosing_copies_in_each_mode() {
        let inner = repeat(1..3, 4095, None);
        let outer = repeat(0..4, 256, Some(8));
        let empty = repeat(4..4, i64::MAX, Some(0));
        assert_eq!(
            walked_copies(&[inner, outer, empty]),
            counts(MAX_WALKED_COPIES, 4095)
        );
        let inner = repeat(1..3, 7, None);
        let outer = repeat(0..4, 8, None);
        let common = repeat(2..3, 3, Some(8));
        // 8 outer, 56 inner, and 168 common copies. The first retry
        // leaves the inner common period summarized.
        assert_eq!(walked_copies(&[common, inner, outer]), counts(232, 64));
    }

    #[test]
    fn reports_the_exact_budget_crossing() {
        let limit = MAX_WALKED_COPIES;
        assert!(refuse_past_budget(BigUint::from(limit)).is_ok());
        let error = refuse_past_budget(BigUint::from(limit + 1)).unwrap_err();
        assert_eq!(
            error.to_string(),
            "the controller check would play 1048577 copies of rolled loops one by one, more \
             than the 1048576 it plays: their events interleave with others on one line or depend \
             on a readout before the loop, so they cannot be counted from one copy; give the loops \
             fewer iterations"
        );
        let deep = [
            repeat(2..3, i64::MAX, None),
            repeat(1..4, i64::MAX, None),
            repeat(0..5, i64::MAX, None),
        ];
        let expected = BigUint::from(i64::MAX as u64);
        let expected = expected.clone() + &expected * &expected + expected.pow(3);
        assert_eq!(walked_copies(&deep).all, expected);
    }

    #[test]
    fn refuses_over_budget_distinct_periods_before_retrying() {
        let mut walked = Vec::new();
        let error = retry_shared_lines(
            CheckScope::Explicit,
            |mode| {
                walked.push(mode);
                Ok(summary(vec![repeat(
                    0..1,
                    (MAX_WALKED_COPIES + 1) as i64,
                    None,
                )]))
            },
            |_| Ok(SummaryDecision::<()>::NeedsWalk),
            || -> Result<(), Error> { panic!("full walk exceeds the budget") },
        )
        .unwrap_err();
        assert!(
            matches!(error, RetryError::Budget(copies) if copies == BigUint::from(MAX_WALKED_COPIES + 1))
        );
        assert_eq!(walked, [TimedSummary::LinePeriods]);
    }

    #[test]
    fn retries_common_periods_before_the_full_budget_check() {
        let mut walked = Vec::new();
        let result = retry_shared_lines(
            CheckScope::Explicit,
            |mode| {
                walked.push(mode);
                let mut repeats = vec![repeat(0..2, MAX_WALKED_COPIES as i64, Some(8))];
                if mode == TimedSummary::LinePeriods {
                    repeats.insert(0, repeat(1..2, 2, None));
                }
                Ok(summary(repeats))
            },
            |data| {
                Ok(if data.repeats.len() == 2 {
                    SummaryDecision::NeedsWalk
                } else {
                    SummaryDecision::Complete("compact result")
                })
            },
            || -> Result<(), Error> { panic!("the common-period summary suffices") },
        )
        .unwrap();
        assert_eq!(
            walked,
            [TimedSummary::LinePeriods, TimedSummary::CommonPeriod]
        );
        assert_eq!(result, RetryResult::Summary("compact result"));
    }

    #[test]
    fn uses_initial_full_count_even_after_the_common_retry_has_no_repeats() {
        for limit_delta in 0..=1 {
            let steps = RefCell::new(Vec::new());
            let result = retry_shared_lines(
                CheckScope::Explicit,
                |mode| {
                    steps.borrow_mut().push(mode);
                    if mode == TimedSummary::CommonPeriod {
                        return Ok(summary(Vec::new()));
                    }
                    Ok(summary(vec![
                        repeat(1..2, 4095, None),
                        repeat(0..3, 256, Some(8)),
                        // An empty row contributes nothing at the limit.
                        repeat(3..(3 + limit_delta), 1, Some(8)),
                    ]))
                },
                |_| Ok(SummaryDecision::<()>::NeedsWalk),
                || {
                    steps.borrow_mut().push(TimedSummary::Full);
                    Ok("unrolled result")
                },
            );
            if limit_delta == 0 {
                assert_eq!(result.unwrap(), RetryResult::Full("unrolled result"));
                assert_eq!(
                    steps.into_inner(),
                    [
                        TimedSummary::LinePeriods,
                        TimedSummary::CommonPeriod,
                        TimedSummary::Full,
                    ]
                );
            } else {
                assert!(matches!(result, Err(RetryError::Budget(copies))
                    if copies == BigUint::from(MAX_WALKED_COPIES + 1)));
                assert_eq!(
                    steps.into_inner(),
                    [TimedSummary::LinePeriods, TimedSummary::CommonPeriod]
                );
            }
        }
    }

    #[test]
    fn compact_results_and_pending_shapes_skip_retries() {
        for expected in [RetryResult::Summary("compact"), RetryResult::Pending] {
            let mut calls = 0;
            let result = retry_shared_lines(
                CheckScope::Explicit,
                |mode| {
                    calls += 1;
                    assert_eq!(mode, TimedSummary::LinePeriods);
                    Ok(summary(vec![repeat(0..1, i64::MAX, None)]))
                },
                |_| {
                    Ok(match expected {
                        RetryResult::Summary(text) => SummaryDecision::Complete(text),
                        _ => SummaryDecision::Pending,
                    })
                },
                || -> Result<(), Error> { panic!("no fallback has been requested") },
            )
            .unwrap();
            assert_eq!(calls, 1);
            assert_eq!(result, expected);
        }
    }

    #[test]
    fn configured_replay_uses_the_larger_full_copy_count() {
        for scope in [CheckScope::Explicit, CheckScope::Configured] {
            let count = MAX_WALKED_COPIES + 1;
            let result = retry_shared_lines(
                scope,
                |mode| {
                    let repeats = match mode {
                        TimedSummary::LinePeriods => vec![repeat(0..1, 2, None)],
                        TimedSummary::CommonPeriod => vec![repeat(0..1, count as i64, Some(4))],
                        TimedSummary::Full => unreachable!(),
                    };
                    Ok(summary(repeats))
                },
                |_| Ok(SummaryDecision::<()>::NeedsWalk),
                || Ok("full"),
            );
            match scope {
                CheckScope::Explicit => assert_eq!(result.unwrap(), RetryResult::Full("full")),
                CheckScope::Configured => {
                    assert!(
                        matches!(result, Err(RetryError::Budget(copies)) if copies == BigUint::from(count))
                    );
                }
            }
        }
    }
}
