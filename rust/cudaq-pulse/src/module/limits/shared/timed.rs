// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cmp::Reverse, collections::BTreeMap};

use crate::module::detail::timed::{
    TimedDetail, TimedRepeat,
    retry::{MAX_WALKED_COPIES, SummaryDecision},
};

use super::{
    COUNT_OVERFLOW, DetailCondition, Error, PulseKind, SharedGroups, SharedOutput, Tone, ToneCheck,
    ToneSweep, periodic, sweep_tones,
};

const TIMING_OVERFLOW: Error = Error::UnsupportedControllerReport("shared tone time overflows");

struct Item<'a> {
    window: (i64, i64),
    body: ItemBody<'a>,
}

enum ItemBody<'a> {
    Single(Tone<'a>),
    Repeated(Repeat, Vec<Item<'a>>),
}

#[derive(Clone, Copy)]
struct Repeat {
    begin: usize,
    period: i64,
    copies: u64,
    parted: bool,
    adjacent: bool,
}

impl<'a> Item<'a> {
    fn single(tone: Tone<'a>) -> Self {
        Self {
            window: (tone.start, tone.end),
            body: ItemBody::Single(tone),
        }
    }

    fn repeated(
        items: Vec<Self>,
        period: i64,
        copies: i64,
        parted: bool,
        begin: usize,
    ) -> Result<Self, Error> {
        let start = items.iter().map(|item| item.window.0).min().unwrap();
        let end = items.iter().map(|item| item.window.1).max().unwrap();
        let last = (copies - 1).checked_mul(period).ok_or(TIMING_OVERFLOW)?;
        let last_end = end.checked_add(last).ok_or(TIMING_OVERFLOW)?;
        Ok(Self {
            window: (start, last_end),
            body: ItemBody::Repeated(
                Repeat {
                    begin,
                    period,
                    copies: copies as u64,
                    parted,
                    adjacent: end.checked_sub(start).is_some_and(|span| span <= period),
                },
                items,
            ),
        })
    }

    fn any_condition(&self, predicate: &mut impl FnMut(&DetailCondition) -> bool) -> bool {
        match &self.body {
            ItemBody::Single(tone) => tone.conditions.iter().any(predicate),
            ItemBody::Repeated(_, items) => items.iter().any(|item| item.any_condition(predicate)),
        }
    }
}

pub(super) fn summarize(
    groups: &SharedGroups,
    outputs: &[SharedOutput],
    preview: &TimedDetail,
) -> Result<SummaryDecision<Vec<(usize, ToneCheck)>>, Error> {
    let mut grouped = vec![Some(Vec::new()); outputs.len()];
    for (index, event) in preview.events.iter().enumerate() {
        let Some(line) = event.line.and_then(|line| usize::try_from(line).ok()) else {
            continue;
        };
        let Some(group) = groups.by_handle.get(line).copied().flatten() else {
            continue;
        };
        let kind = match event.kind.as_str() {
            "drive" => PulseKind::Drive,
            "readout" => PulseKind::Readout,
            "probe" => PulseKind::Probe,
            _ => continue,
        };
        match (event.segment, event.timing.start.zip(event.timing.end)) {
            (0, Some((start, end))) => {
                if let Some(tones) = &mut grouped[group] {
                    tones.push((
                        line,
                        Tone {
                            start,
                            end,
                            index,
                            kind,
                            qudit: event.qudit,
                            conditions: &event.conditions,
                            iteration: None,
                            weight: 1,
                        },
                    ));
                }
            }
            _ => grouped[group] = None,
        }
    }
    let mut repeats: Vec<_> = preview
        .repeats
        .iter()
        .filter(|r| !r.range.is_empty())
        .collect();
    repeats.sort_by_key(|repeat| (repeat.range.start, Reverse(repeat.range.end)));

    let mut found = Vec::with_capacity(groups.order.len());
    let mut counted = false;
    let mut budget = MAX_WALKED_COPIES;
    for &(group, handles) in &groups.order {
        let checked = if handles < 2 {
            ToneCheck::Counted(ToneSweep::default())
        } else if let Some(tones) = &grouped[group] {
            match project_items(tones, &repeats)? {
                Some(items) => match check_items(items, &outputs[group], &mut budget)? {
                    SummaryDecision::NeedsWalk => return Ok(SummaryDecision::NeedsWalk),
                    SummaryDecision::Complete(sweep) => {
                        counted = true;
                        ToneCheck::Counted(sweep)
                    }
                    SummaryDecision::Pending => ToneCheck::Unresolved { rolled: true },
                },
                None => ToneCheck::Unresolved { rolled: true },
            }
        } else {
            ToneCheck::Unresolved { rolled: false }
        };
        found.push((group, checked));
    }
    Ok(if counted {
        SummaryDecision::Complete(found)
    } else {
        SummaryDecision::Pending
    })
}

fn project_items<'a>(
    tones: &[(usize, Tone<'a>)],
    mut repeats: &[&TimedRepeat],
) -> Result<Option<Vec<Item<'a>>>, Error> {
    let mut items = Vec::new();
    let mut at = 0;
    while let Some((&repeat, rest)) = repeats.split_first() {
        // Repeat ranges are nested and sorted outer-first by the preview reader.
        let child_count = rest.partition_point(|child| child.range.start < repeat.range.end);
        let (children, rest) = rest.split_at(child_count);
        repeats = rest;
        let begin = tones.partition_point(|(_, tone)| tone.index < repeat.range.start);
        let end = tones.partition_point(|(_, tone)| tone.index < repeat.range.end);
        if begin == end {
            continue;
        }
        items.extend(tones[at..begin].iter().map(|(_, tone)| Item::single(*tone)));
        let mut by_period = BTreeMap::<i64, Vec<_>>::new();
        for &(line, tone) in &tones[begin..end] {
            let period = repeat.period_on(line);
            if period < 0 {
                return Ok(None);
            }
            by_period.entry(period).or_default().push((line, tone));
        }
        let parted = by_period.len() > 1;
        for (period, tones) in by_period {
            let Some(body) = project_items(&tones, children)? else {
                return Ok(None);
            };
            items.push(Item::repeated(
                body,
                period,
                repeat.copies,
                parted,
                repeat.range.start,
            )?);
        }
        at = end;
    }
    items.extend(tones[at..].iter().map(|(_, tone)| Item::single(*tone)));
    Ok(Some(items))
}

fn check_items(
    items: Vec<Item<'_>>,
    output: &SharedOutput,
    budget: &mut u64,
) -> Result<SummaryDecision<ToneSweep>, Error> {
    let crowded = crowded_repeats(&items);
    if !crowded.is_empty() {
        if across_branch(&items, &crowded) {
            // A loop in a branch arm beside the branch's other arm.
            return Ok(SummaryDecision::NeedsWalk);
        }
        let trains = crowded.iter().all(|&i| {
            let ItemBody::Repeated(repeat, body) = &items[i].body else {
                unreachable!()
            };
            repeat.period > 0
                && body.iter().all(|item| {
                    matches!(item.body, ItemBody::Single(tone)
                    if tone.end.checked_sub(tone.start).is_some_and(|span| span <= repeat.period))
                })
        });
        let branched_parts = crowded.iter().any(|&i| {
            matches!(items[i].body, ItemBody::Repeated(repeat, _) if repeat.parted)
                && items[i].any_condition(&mut |_| true)
        });
        if trains && branched_parts {
            // A branch across lines of different periods.
            return Ok(SummaryDecision::NeedsWalk);
        }
        if !trains {
            return Ok(SummaryDecision::Pending);
        }
    }

    let mut sweep = ToneSweep::default();
    let mut crowded = crowded.into_iter().peekable();
    let mut singles = Vec::new();
    let mut recurring = Vec::new();
    let mut pending = false;
    for (index, item) in items.into_iter().enumerate() {
        match item.body {
            ItemBody::Single(tone) => singles.push(tone),
            ItemBody::Repeated(repeat, body) if crowded.next_if_eq(&index).is_some() => {
                recurring.extend(body.into_iter().map(|item| {
                    let ItemBody::Single(tone) = item.body else {
                        unreachable!()
                    };
                    (tone, repeat)
                }));
            }
            ItemBody::Repeated(repeat, body) => {
                // Disjoint copies have the same tones and the same choices in each copy.
                match check_items(body, output, budget)? {
                    SummaryDecision::Complete(local) => {
                        add_sweep(&mut sweep, local, repeat.copies)?
                    }
                    SummaryDecision::NeedsWalk => return Ok(SummaryDecision::NeedsWalk),
                    SummaryDecision::Pending => pending = true,
                }
            }
        }
    }
    if recurring.is_empty() {
        add_sweep(&mut sweep, sweep_tones(singles, output)?, 1)?;
    } else if !count_periodic(&mut sweep, &singles, &recurring, output, budget)? {
        return Ok(SummaryDecision::NeedsWalk);
    }
    Ok(if pending {
        SummaryDecision::Pending
    } else {
        SummaryDecision::Complete(sweep)
    })
}

fn count_periodic(
    sweep: &mut ToneSweep,
    singles: &[Tone<'_>],
    recurring: &[(Tone<'_>, Repeat)],
    output: &SharedOutput,
    budget: &mut u64,
) -> Result<bool, Error> {
    let shape = |tone: &Tone<'_>| periodic::Tone {
        index: tone.index,
        start: tone.start,
        end: tone.end,
    };
    let original: BTreeMap<_, _> = singles
        .iter()
        .chain(recurring.iter().map(|(tone, _)| tone))
        .map(|tone| (tone.index, *tone))
        .collect();
    let singles: Vec<_> = singles.iter().map(shape).collect();
    let trains: Vec<_> = recurring
        .iter()
        .map(|(tone, repeat)| periodic::Train {
            tone: shape(tone),
            repeat: repeat.begin,
            period: repeat.period as u64,
            copies: repeat.copies,
        })
        .collect();
    let mut counted = Ok(());
    let visit = periodic::visit_periodic_cuts(&singles, &trains, budget, |rows| {
        if counted.is_ok() {
            let played = rows
                .iter()
                .map(|row| Tone {
                    start: row.tone.start,
                    end: row.tone.end,
                    iteration: row.iteration,
                    weight: row.weight,
                    ..original[&row.tone.index]
                })
                .collect();
            counted = sweep_tones(played, output).and_then(|local| add_sweep(sweep, local, 1));
        }
    });
    counted?;
    match visit {
        Ok(()) => Ok(true),
        Err(periodic::PeriodicError::InvalidTiming) => Err(TIMING_OVERFLOW),
        Err(periodic::PeriodicError::WorkBudget) => Ok(false),
    }
}

fn add_sweep(sweep: &mut ToneSweep, local: ToneSweep, copies: u64) -> Result<(), Error> {
    let total = local.count.checked_mul(copies).ok_or(COUNT_OVERFLOW)?;
    sweep.count = sweep.count.checked_add(total).ok_or(COUNT_OVERFLOW)?;
    if let Some((key, message)) = local.first
        && sweep.first.as_ref().is_none_or(|(first, _)| key < *first)
    {
        sweep.first = Some((key, message));
    }
    Ok(())
}

fn crowded_repeats(items: &[Item<'_>]) -> Vec<usize> {
    let mut by_start: Vec<_> = (0..items.len()).collect();
    by_start.sort_unstable_by_key(|&index| items[index].window.0);
    let mut highest = (i64::MIN, usize::MAX);
    let mut second = i64::MIN;
    let mut before = Vec::with_capacity(items.len());
    for &index in &by_start {
        let end = items[index].window.1;
        if end > highest.0 {
            second = highest.0;
            highest = (end, index);
        } else if end > second {
            second = end;
        }
        before.push((highest, second));
    }
    items
        .iter()
        .enumerate()
        .filter_map(|(index, item)| {
            let ItemBody::Repeated(repeat, _) = item.body else {
                return None;
            };
            let (start, end) = item.window;
            let left = by_start.partition_point(|&other| items[other].window.0 < end);
            let shared = left > 0 && {
                let ((highest, at), second) = before[left - 1];
                (if at == index { second } else { highest }) > start
            };
            (shared || !repeat.adjacent).then_some(index)
        })
        .collect()
}

fn across_branch(items: &[Item<'_>], crowded: &[usize]) -> bool {
    let mut arms = BTreeMap::<i64, [Option<(usize, bool)>; 2]>::new();
    for (item, node) in items.iter().enumerate() {
        // Record every applicable arm, including those inside nested repeats.
        node.any_condition(&mut |condition| {
            let owners = &mut arms.entry(condition.branch).or_default()[usize::from(condition.arm)];
            let (first, several) = owners.get_or_insert((item, false));
            *several |= *first != item;
            false
        });
    }
    crowded.iter().any(|&item| {
        items[item].any_condition(&mut |condition| {
            arms[&condition.branch][usize::from(!condition.arm)]
                .is_some_and(|(first, several)| first != item || several)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(index: usize, end: i64, conditions: &[DetailCondition]) -> Tone<'_> {
        Tone {
            start: 0,
            end,
            index,
            kind: PulseKind::Readout,
            qudit: Some(index as i64),
            conditions,
            iteration: None,
            weight: 1,
        }
    }

    fn branch(arm: bool) -> DetailCondition {
        DetailCondition {
            branch: 4,
            arm,
            test: "test".into(),
            readouts: vec![],
            answers: vec![],
            result: None,
            expression: None,
            measurements: None,
        }
    }

    #[test]
    fn the_group_sweep_counts_billions_of_distinct_periods_compactly() {
        let tone = |index, end| Tone {
            start: 0,
            end,
            index,
            kind: PulseKind::Readout,
            qudit: Some(index as i64),
            conditions: &[],
            iteration: None,
            weight: 1,
        };
        let copies = 2_700_000_000;
        let items = vec![
            Item::repeated(vec![Item::single(tone(0, 100))], 100, copies, true, 0).unwrap(),
            Item::repeated(vec![Item::single(tone(1, 160))], 160, copies, true, 0).unwrap(),
        ];
        let output = SharedOutput {
            label: "the shared readout line".into(),
            tones: 1,
        };
        let mut budget = MAX_WALKED_COPIES;
        let SummaryDecision::Complete(result) = check_items(items, &output, &mut budget).unwrap()
        else {
            panic!("a modest common period must finish the check");
        };
        assert_eq!(result.count, 4_050_000_000);
        assert!(result.violation(&output).unwrap().contains(
            "from cycle 0 (the readouts of qudits 0, 1), and does so 4049999999 more times"
        ));
        assert!(MAX_WALKED_COPIES - budget < 64);
    }

    #[test]
    fn a_crowded_common_period_keeps_branch_arms_exclusive() {
        let branch = |arm| DetailCondition {
            branch: 4,
            arm,
            test: "test".into(),
            readouts: vec![],
            answers: vec![],
            result: None,
            expression: None,
            measurements: None,
        };
        let then_arm = [branch(true)];
        let else_arm = [branch(false)];
        let tone = |index, end, conditions| Tone {
            start: 0,
            end,
            index,
            kind: PulseKind::Drive,
            qudit: Some(index as i64),
            conditions,
            iteration: None,
            weight: 1,
        };
        for (limit, expected) in [(1, 6), (2, 0)] {
            let items = vec![
                Item::single(tone(0, 30, &[])),
                Item::repeated(
                    vec![
                        Item::single(tone(1, 10, &then_arm)),
                        Item::single(tone(2, 10, &else_arm)),
                    ],
                    10,
                    3,
                    false,
                    1,
                )
                .unwrap(),
            ];
            let output = SharedOutput {
                label: "the shared drive line".into(),
                tones: limit,
            };
            let mut budget = MAX_WALKED_COPIES;
            let SummaryDecision::Complete(result) =
                check_items(items, &output, &mut budget).unwrap()
            else {
                panic!("the overlapping singleton and common repeat must be counted");
            };
            assert_eq!(result.count, expected);
        }
    }

    #[test]
    fn disjoint_nested_copies_count_without_expansion() {
        let inner = Item::repeated(
            vec![
                Item::single(tone(1, 10, &[])),
                Item::single(tone(2, 10, &[])),
            ],
            10,
            17,
            false,
            1,
        )
        .unwrap();
        let outer = Item::repeated(vec![inner], 170, 200_000, false, 0).unwrap();
        let output = SharedOutput {
            label: "the shared readout line".into(),
            tones: 1,
        };
        let mut budget = MAX_WALKED_COPIES;
        let SummaryDecision::Complete(sweep) =
            check_items(vec![outer], &output, &mut budget).unwrap()
        else {
            panic!("isolated nested loops are counted from their first copy");
        };
        assert_eq!(sweep.count, 3_400_000);
        assert_eq!(budget, MAX_WALKED_COPIES);
    }

    #[test]
    fn a_nested_loop_still_detects_the_opposite_arm() {
        let positive = [branch(true)];
        let negative = [branch(false)];
        let inner =
            Item::repeated(vec![Item::single(tone(1, 10, &positive))], 10, 31, false, 1).unwrap();
        let outer = Item::repeated(vec![inner], 310, 39, false, 0).unwrap();
        let other = Item::single(tone(2, 100, &negative));
        let output = SharedOutput {
            label: "the shared readout line".into(),
            tones: 1,
        };
        let mut budget = MAX_WALKED_COPIES;
        assert!(matches!(
            check_items(vec![outer, other], &output, &mut budget).unwrap(),
            SummaryDecision::NeedsWalk,
        ));
    }
}
