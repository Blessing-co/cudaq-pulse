// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

pub(super) const MAX_SWEEP_EVENTS: usize = 1 << 22;

/// One timed tone in the first copy, or one tone outside any loop.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tone {
    pub(super) index: usize,
    pub(super) start: i64,
    pub(super) end: i64,
}

/// Consecutive nonoverlapping copies of one tone.
#[derive(Clone, Copy, Debug)]
pub(super) struct Train {
    pub(super) tone: Tone,
    /// Identifies the original loop and the expanded outer copies containing it.
    pub(super) repeat: usize,
    pub(super) period: u64,
    pub(super) copies: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Occurrence {
    pub(super) tone: Tone,
    pub(super) iteration: Option<(usize, u64)>,
    /// Number of starts this record represents. A zero weight seeds the sweep
    /// with a tone already playing at the left edge of the window.
    pub(super) weight: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PeriodicError {
    InvalidTiming,
    WorkBudget,
}

#[derive(Default)]
struct Cut {
    single_starts: Vec<usize>,
    single_ends: Vec<usize>,
    train_starts: Vec<usize>,
    train_ends: Vec<usize>,
}

/// Visit one repeating stretch at a time, including the events playing at its
/// left edge. Callers order equal starts by their original walk paths before
/// sweeping. The budget counts distinct loop copies per active period.
pub(super) fn visit_periodic_cuts(
    singles: &[Tone],
    trains: &[Train],
    budget: &mut u64,
    mut visit: impl FnMut(&mut [Occurrence]),
) -> Result<(), PeriodicError> {
    let mut cuts = BTreeMap::<i128, Cut>::new();
    for (index, tone) in singles.iter().enumerate() {
        let (start, end) = checked_timing(*tone)?;
        cuts.entry(start).or_default().single_starts.push(index);
        cuts.entry(start + 1).or_default();
        cuts.entry(end).or_default().single_ends.push(index);
    }
    for (index, train) in trains.iter().enumerate() {
        let (start, end) = checked_timing(train.tone)?;
        if train.period == 0 || train.copies == 0 || end - start > i128::from(train.period) {
            return Err(PeriodicError::InvalidTiming);
        }
        // Reject a train whose final physical event would exceed the native
        // cycle range, before counting or allocating its representative rows.
        let last = i128::from(train.period)
            .checked_mul(i128::from(train.copies - 1))
            .ok_or(PeriodicError::InvalidTiming)?;
        if last > i128::from(i64::MAX) - end {
            return Err(PeriodicError::InvalidTiming);
        }
        let final_edge = (end + last).max(start + last + 1);
        cuts.entry(start).or_default().train_starts.push(index);
        cuts.entry(final_edge).or_default().train_ends.push(index);
    }

    let Some(&end) = cuts.keys().next_back() else {
        return Ok(());
    };
    cuts.entry(end + 1).or_default();
    let mut cuts = cuts.into_iter().peekable();
    let mut playing = BTreeSet::new();
    let mut recurring = BTreeSet::new();
    let mut sweep = Vec::new();
    while let Some((since, cut)) = cuts.next() {
        let Some(&(until, _)) = cuts.peek() else {
            break;
        };
        for ended in cut.single_ends {
            playing.remove(&ended);
        }
        for &started in &cut.single_starts {
            if singles[started].end > singles[started].start {
                playing.insert(started);
            }
        }
        for ended in cut.train_ends {
            recurring.remove(&ended);
        }
        recurring.extend(cut.train_starts);
        if recurring.is_empty() && cut.single_starts.is_empty() {
            continue;
        }

        let elapsed = until - since;
        let mut period = 1;
        for &index in &recurring {
            let step = i128::from(trains[index].period);
            let factor = period / gcd(period, step);
            if factor > elapsed / step {
                period = elapsed;
                break;
            }
            period = factor * step;
        }
        let period = if recurring.is_empty() {
            elapsed
        } else {
            period.min(elapsed)
        };
        let sample_end = since + period;
        let (whole, tail) = (elapsed / period, elapsed % period);

        let mut ranges = Vec::new();
        let mut spent = BTreeMap::<(usize, u64), u64>::new();
        let zero_singles = cut
            .single_starts
            .iter()
            .copied()
            .filter(|&index| singles[index].start == singles[index].end);
        let mut rows = playing.len().saturating_add(zero_singles.clone().count());
        for &index in &recurring {
            let train = trains[index];
            let step = i128::from(train.period);
            let first = ceil_div(since - i128::from(train.tone.end), step).max(0);
            let final_copy = (ceil_div(sample_end - i128::from(train.tone.start), step) - 1)
                .min(i128::from(train.copies - 1));
            if final_copy < first {
                continue;
            }
            let count = (final_copy - first + 1) as u64;
            rows = rows.saturating_add(usize::try_from(count).unwrap_or(usize::MAX));
            if rows > MAX_SWEEP_EVENTS {
                return Err(PeriodicError::WorkBudget);
            }
            let charged = spent.entry((train.repeat, train.period)).or_default();
            *charged = (*charged).max(count);
            ranges.push((train, first as u64..=final_copy as u64));
        }
        if rows > MAX_SWEEP_EVENTS {
            return Err(PeriodicError::WorkBudget);
        }
        let charged = spent.into_values().try_fold(0_u64, u64::checked_add);
        *budget = charged
            .and_then(|used| budget.checked_sub(used))
            .ok_or(PeriodicError::WorkBudget)?;

        sweep.clear();
        for index in playing.iter().copied().chain(zero_singles) {
            let tone = singles[index];
            sweep.push(Occurrence {
                tone,
                iteration: None,
                weight: u64::from(i128::from(tone.start) == since),
            });
        }
        for (train, copies) in ranges {
            for copy in copies {
                let shift = i128::from(copy) * i128::from(train.period);
                let start = i128::from(train.tone.start) + shift;
                let end = i128::from(train.tone.end) + shift;
                let weight = if start < since {
                    0
                } else {
                    whole + i128::from(start - since < tail)
                };
                sweep.push(Occurrence {
                    tone: Tone {
                        index: train.tone.index,
                        start: start as i64,
                        end: end as i64,
                    },
                    iteration: Some((train.repeat, copy)),
                    weight: weight as u64,
                });
            }
        }
        visit(&mut sweep);
    }
    Ok(())
}

fn checked_timing(tone: Tone) -> Result<(i128, i128), PeriodicError> {
    if tone.end < tone.start {
        return Err(PeriodicError::InvalidTiming);
    }
    Ok((i128::from(tone.start), i128::from(tone.end)))
}

fn ceil_div(value: i128, divisor: i128) -> i128 {
    value.div_euclid(divisor) + i128::from(value.rem_euclid(divisor) != 0)
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn overlaps(events: &mut [Occurrence], tally: &mut (Option<i64>, u64)) {
        events.sort_unstable_by_key(|event| (event.tone.start, event.tone.index, event.iteration));
        let mut playing = Vec::new();
        for occurrence in events {
            playing.retain(|&end| end > occurrence.tone.start);
            if !playing.is_empty() && occurrence.weight != 0 {
                tally.0.get_or_insert(occurrence.tone.start);
                tally.1 += occurrence.weight;
            }
            playing.push(occurrence.tone.end);
        }
    }

    fn swept(singles: &[Tone], trains: &[Train]) -> (Option<i64>, u64) {
        let mut result = (None, 0);
        visit_periodic_cuts(singles, trains, &mut (1 << 20), |chunk| {
            overlaps(chunk, &mut result);
        })
        .unwrap();
        result
    }

    fn fully_expanded(singles: &[Tone], trains: &[Train]) -> (Option<i64>, u64) {
        let mut occurrences: Vec<_> = singles
            .iter()
            .map(|&tone| Occurrence {
                tone,
                iteration: None,
                weight: 1,
            })
            .collect();
        for train in trains {
            for copy in 0..train.copies {
                let shift = (copy * train.period) as i64;
                occurrences.push(Occurrence {
                    tone: Tone {
                        start: train.tone.start + shift,
                        end: train.tone.end + shift,
                        ..train.tone
                    },
                    iteration: Some((train.repeat, copy)),
                    weight: 1,
                });
            }
        }
        let mut result = (None, 0);
        overlaps(&mut occurrences, &mut result);
        result
    }

    #[test]
    fn counts_billions_of_starts_from_one_common_period() {
        let trains = [
            Train {
                tone: Tone {
                    index: 0,
                    start: 0,
                    end: 8,
                },
                repeat: 0,
                period: 12,
                copies: 2_700_000_000,
            },
            Train {
                tone: Tone {
                    index: 1,
                    start: 5,
                    end: 9,
                },
                repeat: 0,
                period: 12,
                copies: 2_700_000_000,
            },
        ];
        let mut visited = 0;
        let mut result = (None, 0);
        visit_periodic_cuts(&[], &trains, &mut 16, |chunk| {
            visited += chunk.len();
            overlaps(chunk, &mut result);
        })
        .unwrap();
        assert_eq!(result, (Some(5), 2_700_000_000));
        assert!(visited <= 16);
    }

    #[test]
    fn agrees_with_expansion_across_periods_and_single_boundaries() {
        let mut generator = 121u64;
        let mut take = |max| {
            generator = generator.wrapping_mul(6364136223846793005).wrapping_add(1);
            (generator >> 32) % max
        };
        for _ in 0..750 {
            let singles: Vec<_> = (0..take(6) as usize)
                .map(|index| {
                    let start = take(120) as i64 - 20;
                    Tone {
                        index,
                        start,
                        end: start + take(40) as i64,
                    }
                })
                .collect();
            let trains: Vec<_> = (0..take(7) as usize)
                .map(|index| {
                    let period = 1 + take(19);
                    let start = take(90) as i64 - 20;
                    Train {
                        tone: Tone {
                            index: 10 + index,
                            start,
                            end: start + take(period + 1) as i64,
                        },
                        repeat: index % 2,
                        period,
                        copies: 1 + take(40),
                    }
                })
                .collect();
            assert_eq!(swept(&singles, &trains), fully_expanded(&singles, &trains));
        }
    }

    #[test]
    fn catches_expensive_and_out_of_range_trains_before_expansion() {
        let base = Train {
            tone: Tone {
                index: 0,
                start: 0,
                end: 1,
            },
            repeat: 0,
            period: 10_000,
            copies: 100_000,
        };
        let other = Train {
            repeat: 1,
            period: 10_007,
            ..base
        };
        let mut budget = 10;
        assert_eq!(
            visit_periodic_cuts(&[], &[base, other], &mut budget, |_| {
                panic!("an oversized common interval must fail before visiting a cut");
            }),
            Err(PeriodicError::WorkBudget)
        );
        let oversized = Train {
            period: u64::MAX,
            copies: u64::MAX,
            ..base
        };
        assert_eq!(
            visit_periodic_cuts(&[], &[oversized], &mut budget, |_| {
                panic!("a train outside the cycle range cannot be visited");
            }),
            Err(PeriodicError::InvalidTiming)
        );

        let edge = Tone {
            index: 0,
            start: i64::MAX,
            end: i64::MAX,
        };
        let mut starts = 0;
        visit_periodic_cuts(&[edge], &[], &mut budget, |events| {
            starts += events.iter().map(|event| event.weight).sum::<u64>();
        })
        .unwrap();
        assert_eq!(starts, 1);
    }
}
