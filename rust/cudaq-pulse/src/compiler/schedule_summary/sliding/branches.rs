// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{BTreeMap, BTreeSet, Error, Steps, Window, record, spend};

type Arms = BTreeMap<i64, bool>;

pub(super) fn forms_tree(pulses: &[&Window<'_>]) -> bool {
    let mut parents = BTreeMap::new();
    for pulse in pulses {
        let mut parent = None;
        for condition in pulse.conditions {
            if *parents.entry(condition.branch).or_insert(parent) != parent {
                return false;
            }
            parent = Some((condition.branch, condition.arm));
        }
    }
    true
}

pub(super) fn count(pulses: &[&Window<'_>], budget: &mut usize) -> Result<Steps, Error> {
    let mut edges = Vec::with_capacity(2 * pulses.len());
    let mut paths = Vec::with_capacity(pulses.len());
    for (index, pulse) in pulses.iter().enumerate() {
        spend(budget, pulse.conditions.len())?;
        paths.push(
            pulse
                .conditions
                .iter()
                .map(|c| (c.branch, c.arm))
                .collect::<Arms>(),
        );
        if pulse.start < pulse.end {
            edges.extend([(pulse.start, true, index), (pulse.end, false, index)]);
        }
    }
    edges.sort_unstable();
    let mut active = BTreeSet::new();
    let mut steps = Vec::new();
    for at_cycle in edges.chunk_by(|left, right| left.0 == right.0) {
        for &(_, started, index) in at_cycle {
            if started {
                active.insert(index);
            } else {
                active.remove(&index);
            }
        }
        let count = together(&paths, &active, budget)?;
        record(&mut steps, i128::from(at_cycle[0].0), count as i64);
    }
    Ok(steps)
}

fn together(paths: &[Arms], active: &BTreeSet<usize>, budget: &mut usize) -> Result<usize, Error> {
    spend(budget, active.len())?;
    let mut by_branch = BTreeMap::<i64, Vec<usize>>::new();
    let mut remaining = BTreeSet::new();
    let mut count = 0;
    for &index in active {
        let arms = &paths[index];
        if arms.is_empty() {
            count += 1;
        } else {
            spend(budget, arms.len())?;
            remaining.insert(index);
            for &branch in arms.keys() {
                by_branch.entry(branch).or_default().push(index);
            }
        }
    }
    // Groups sharing no branch execution can each choose their own best arms.
    while let Some(first) = remaining.pop_first() {
        let mut group = vec![first];
        let mut at = 0;
        while let Some(&index) = group.get(at) {
            for key in paths[index].keys() {
                for neighbor in by_branch.remove(key).into_iter().flatten() {
                    if remaining.remove(&neighbor) {
                        group.push(neighbor);
                    }
                }
            }
            at += 1;
        }
        count += best(group, paths, budget)?;
    }
    Ok(count)
}

fn best(group: Vec<usize>, paths: &[Arms], budget: &mut usize) -> Result<usize, Error> {
    let mut best = 0;
    let mut pending = vec![group];
    while let Some(group) = pending.pop() {
        if group.len() <= best {
            continue;
        }
        let mut arms = BTreeMap::<i64, u8>::new();
        for &index in &group {
            let path = &paths[index];
            spend(budget, path.len())?;
            for (&branch, &arm) in path {
                *arms.entry(branch).or_default() |= 1 << usize::from(arm);
            }
        }
        let Some(branch) = arms
            .into_iter()
            .find_map(|(branch, arms)| (arms == 3).then_some(branch))
        else {
            best = group.len();
            continue;
        };
        let surviving = |arm| {
            group
                .iter()
                .copied()
                .filter(|&index| {
                    paths[index]
                        .get(&branch)
                        .is_none_or(|&needed| arm == needed)
                })
                .collect::<Vec<_>>()
        };
        let mut choices = [surviving(false), surviving(true)];
        choices.sort_unstable_by_key(Vec::len);
        pending.extend(choices.into_iter().filter(|choice| choice.len() > best));
    }
    Ok(best)
}
