// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use crate::{Site, SiteKind, SiteTree};

const MAX_COMPARED_EXECUTIONS: u128 = 1 << 16;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Comparison {
    SameShape,
    SameExecutions,
    Uncompared,
    Moved {
        site: Option<i64>,
        original: i64,
        updated: Option<i64>,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum ComparisonError {
    Unsupported,
    AuthoredTraceChanged,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Round {
    number: usize,
    trips: i64,
}

struct Run<'a> {
    site: &'a Site,
    rounds: Vec<Round>,
    count: u128,
}

type Counts<'a> = BTreeMap<(Option<i64>, &'a str), u128>;
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Place<'a> {
    start: i64,
    unnumbered: bool,
    number: Option<i64>,
    operation: &'a str,
    line: Option<usize>,
    tone: Option<usize>,
    end: i64,
}

/// Compare the authored portion of a candidate which has already been placed
/// and verified. Negative site numbers identify inserted fill operations.
/// The caller checks ordinary timing and donor placement on the same-shape
/// path. A comparison budget applies only when the authored loop shape changed.
pub(super) fn compare(
    original: &SiteTree,
    candidate: &SiteTree,
) -> Result<Comparison, ComparisonError> {
    if original.lines != candidate.lines {
        return Err(ComparisonError::Unsupported);
    }
    let original = runs(original)?;
    let candidate = runs(candidate)?;
    if original.len() == candidate.len()
        && original
            .iter()
            .zip(&candidate)
            .all(|(a, b)| a.rounds == b.rounds)
    {
        return Ok(Comparison::SameShape);
    }

    let CountsAndTotal { counts, timed } = count_runs(&original)?;
    if counts != count_runs(&candidate)?.counts {
        return Err(ComparisonError::AuthoredTraceChanged);
    }
    if timed > MAX_COMPARED_EXECUTIONS {
        return Ok(Comparison::Uncompared);
    }
    let original = places(&original)?;
    let candidate = places(&candidate)?;
    let Some(old) = original
        .iter()
        .find_map(|(place, count)| (candidate.get(place) != Some(count)).then_some(place))
    else {
        return Ok(Comparison::SameExecutions);
    };
    let updated = candidate.iter().find_map(|(place, count)| {
        (place.number == old.number
            && place.operation == old.operation
            && original.get(place) != Some(count))
        .then_some(place.start)
    });
    Ok(Comparison::Moved {
        site: old.number,
        original: old.start,
        updated,
    })
}

fn runs(tree: &SiteTree) -> Result<Vec<Run<'_>>, ComparisonError> {
    let mut loops = Vec::<(usize, Round)>::new();
    let mut active_numbers = BTreeMap::new();
    let mut runs = Vec::new();
    for (index, site) in tree.sites.iter().enumerate() {
        while loops.last().is_some_and(|(end, _)| *end == index) {
            loops.pop();
        }
        match &site.kind {
            SiteKind::Loop { trips, body } => {
                if *trips < 0
                    || body.start != index + 1
                    || body.end != site.subtree_end
                    || body.end > loops.last().map_or(tree.sites.len(), |(end, _)| *end)
                {
                    return Err(ComparisonError::Unsupported);
                }
                if !body.is_empty() {
                    loops.push((
                        body.end,
                        Round {
                            number: index,
                            trips: *trips,
                        },
                    ));
                }
            }
            SiteKind::Timed | SiteKind::Sync(_) => {
                if site.number.is_some_and(|number| number < 0)
                    || loops.iter().any(|(_, entry)| entry.trips == 0)
                {
                    continue;
                }
                let count = loops
                    .iter()
                    .try_fold(1_u128, |product, (_, entry)| {
                        product.checked_mul(entry.trips as u128)
                    })
                    .ok_or(ComparisonError::Unsupported)?;
                let mut rounds = Vec::with_capacity(loops.len());
                for (_, entry) in &loops {
                    let next = active_numbers.len();
                    let number = *active_numbers.entry(entry.number).or_insert(next);
                    rounds.push(Round { number, ..*entry });
                }
                if matches!(site.kind, SiteKind::Timed) {
                    validate_timing(site, &rounds)?;
                }
                runs.push(Run {
                    site,
                    rounds,
                    count,
                });
            }
            _ => return Err(ComparisonError::Unsupported),
        }
    }
    Ok(runs)
}

fn validate_timing(site: &Site, rounds: &[Round]) -> Result<(), ComparisonError> {
    if site.variable || site.shifts.len() != rounds.len() {
        return Err(ComparisonError::Unsupported);
    }
    let start = site.start_cycles.ok_or(ComparisonError::Unsupported)?;
    let duration = site.duration_cycles.ok_or(ComparisonError::Unsupported)?;
    let mut earliest = start;
    let mut latest = start
        .checked_add(duration)
        .ok_or(ComparisonError::Unsupported)?;
    for (round, period) in rounds.iter().zip(&site.shifts) {
        if round.trips == 1 {
            continue;
        }
        let distance = period
            .and_then(|p| p.checked_mul(round.trips - 1))
            .ok_or(ComparisonError::Unsupported)?;
        earliest = earliest
            .checked_add(distance.min(0))
            .ok_or(ComparisonError::Unsupported)?;
        latest = latest
            .checked_add(distance.max(0))
            .ok_or(ComparisonError::Unsupported)?;
    }
    if earliest < 0 || latest < earliest || duration < 0 {
        return Err(ComparisonError::Unsupported);
    }
    Ok(())
}

struct CountsAndTotal<'a> {
    counts: Counts<'a>,
    timed: u128,
}

fn count_runs<'a>(runs: &[Run<'a>]) -> Result<CountsAndTotal<'a>, ComparisonError> {
    let mut counts = Counts::new();
    let mut timed = 0_u128;
    for run in runs {
        let key = (run.site.number, run.site.operation.as_str());
        let count = counts.entry(key).or_default();
        *count = count
            .checked_add(run.count)
            .ok_or(ComparisonError::Unsupported)?;
        if matches!(run.site.kind, SiteKind::Timed) {
            timed = timed.saturating_add(run.count);
        }
    }
    Ok(CountsAndTotal { counts, timed })
}

fn places<'a>(runs: &[Run<'a>]) -> Result<BTreeMap<Place<'a>, usize>, ComparisonError> {
    let mut places = BTreeMap::new();
    for run in runs
        .iter()
        .filter(|run| matches!(run.site.kind, SiteKind::Timed))
    {
        let site = run.site;
        let start = site.start_cycles.ok_or(ComparisonError::Unsupported)?;
        let duration = site.duration_cycles.ok_or(ComparisonError::Unsupported)?;
        let mut starts = vec![start];
        for (round, period) in run.rounds.iter().zip(&site.shifts) {
            if round.trips == 1 {
                continue;
            }
            let period = period.ok_or(ComparisonError::Unsupported)?;
            let mut shifted = Vec::new();
            for at in starts {
                for round in 0..round.trips {
                    let next = round
                        .checked_mul(period)
                        .and_then(|shift| at.checked_add(shift))
                        .ok_or(ComparisonError::Unsupported)?;
                    shifted.push(next);
                }
            }
            starts = shifted;
        }
        for start in starts {
            let end = start
                .checked_add(duration)
                .ok_or(ComparisonError::Unsupported)?;
            let place = Place {
                start,
                unnumbered: site.number.is_none(),
                number: site.number,
                operation: &site.operation,
                line: site.line,
                tone: site.tone,
                end,
            };
            *places.entry(place).or_default() += 1;
        }
    }
    Ok(places)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Module, ReadOptions};

    fn wait(number: i64, start: i64, site_index: usize, rolled: bool) -> Site {
        Site {
            kind: SiteKind::Timed,
            operation: "wait".into(),
            number: Some(number),
            line: None,
            tone: None,
            start_cycles: Some(start),
            duration_cycles: Some(1),
            shifts: if rolled { vec![Some(2)] } else { Vec::new() },
            variable: false,
            subtree_end: site_index + 1,
        }
    }

    fn retained(trips: i64, peeled: bool) -> SiteTree {
        let mut sites = Vec::new();
        if peeled {
            sites.push(wait(4, 0, 0, false));
            let mut fill = wait(-1, 1, 1, false);
            fill.operation = "drive".into();
            sites.push(fill);
        }
        let first = sites.len();
        let bound = first + 2;
        sites.push(Site {
            kind: SiteKind::Loop {
                trips: trips - i64::from(peeled),
                body: first + 1..bound,
            },
            operation: "for".into(),
            number: None,
            line: None,
            tone: None,
            start_cycles: None,
            duration_cycles: None,
            shifts: Vec::new(),
            variable: false,
            subtree_end: bound,
        });
        sites.push(wait(4, 2 * i64::from(peeled), first + 1, true));
        SiteTree {
            lines: Vec::new(),
            sites,
        }
    }

    #[test]
    fn a_real_shape_change_reaches_the_budget_after_checking_authored_counts() {
        let plain = retained(65_537, false);
        let mut candidate = retained(65_537, true);
        assert_eq!(compare(&plain, &plain), Ok(Comparison::SameShape));
        assert_eq!(compare(&plain, &candidate), Ok(Comparison::Uncompared));
        candidate.sites[0].number = Some(5);
        assert_eq!(
            compare(&plain, &candidate),
            Err(ComparisonError::AuthoredTraceChanged)
        );
        candidate.sites[0].number = Some(4);
        candidate.sites[3].shifts = vec![None];
        assert_eq!(
            compare(&plain, &candidate),
            Err(ComparisonError::Unsupported)
        );
    }

    #[test]
    fn the_exact_budget_still_checks_where_authored_waits_play() {
        let plain = retained(65_536, false);
        let mut candidate = retained(65_536, true);
        assert_eq!(compare(&plain, &candidate), Ok(Comparison::SameExecutions));
        candidate.sites[3].start_cycles = Some(3);
        assert_eq!(
            compare(&plain, &candidate),
            Ok(Comparison::Moved {
                site: Some(4),
                original: 2,
                updated: Some(3)
            })
        );
    }

    #[test]
    fn compares_candidates_the_python_scheduler_actually_placed() {
        // These are pairs of scheduled modules captured immediately before
        // Python's idle proof. `round` is rounds_the_fill_evens_out with
        // 13 timed ops per round. `sync` is synced_waits with one timed op.
        let cases: &[(&[u8], &[u8], Comparison)] = &[
            (
                include_bytes!("fixtures/round-5041-asap-authored.mlirbc"),
                include_bytes!("fixtures/round-5041-asap-candidate.mlirbc"),
                Comparison::SameExecutions,
            ),
            (
                include_bytes!("fixtures/round-5042-asap-authored.mlirbc"),
                include_bytes!("fixtures/round-5042-asap-candidate.mlirbc"),
                Comparison::Uncompared,
            ),
            (
                include_bytes!("fixtures/sync-65536-alap-authored.mlirbc"),
                include_bytes!("fixtures/sync-65536-alap-candidate.mlirbc"),
                Comparison::Moved {
                    site: Some(4),
                    original: 65_534_000,
                    updated: Some(131_068_000),
                },
            ),
            (
                include_bytes!("fixtures/sync-65537-alap-authored.mlirbc"),
                include_bytes!("fixtures/sync-65537-alap-candidate.mlirbc"),
                Comparison::Uncompared,
            ),
        ];
        for (authored, candidate, expected) in cases {
            let sites = |bytes| {
                Module::read(bytes, &ReadOptions::default())
                    .unwrap()
                    .site_tree()
                    .unwrap()
            };
            let comparison = compare(&sites(authored), &sites(candidate)).unwrap();
            assert_eq!(&comparison, expected);
        }
    }
}
