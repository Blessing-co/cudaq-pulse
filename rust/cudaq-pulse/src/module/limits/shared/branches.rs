// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

type Path = Vec<(i64, bool)>;

/// Select active tones that can play in the same branch execution as the
/// incoming tone. Positions preserve the diagnostic's scheduled order.
pub(super) fn compatible_tones(
    active: impl Iterator<Item = usize>,
    incoming: usize,
    paths: &[Path],
) -> Vec<usize> {
    let mut nodes: Vec<_> = active
        .filter(|&index| !apart(&paths[index], &paths[incoming]))
        .collect();
    nodes.sort_unstable();
    nested(&nodes, paths).unwrap_or_else(|| split(nodes, paths))
}

fn apart(left: &Path, right: &Path) -> bool {
    left.iter().any(|(branch, arm)| {
        right
            .iter()
            .any(|(other, selected)| branch == other && arm != selected)
    })
}

#[derive(Default)]
struct Arm {
    tones: Vec<usize>,
    // Keep the order in which each branch's arms first appear.
    branches: BTreeMap<i64, Vec<(bool, usize)>>,
}

fn nested(tones: &[usize], paths: &[Path]) -> Option<Vec<usize>> {
    let mut tree = vec![Arm::default()];
    let mut parents = BTreeMap::new();
    for &tone in tones {
        let mut at = 0;
        for &(branch, arm) in &paths[tone] {
            if *parents.entry(branch).or_insert(at) != at {
                return None;
            }
            let child = tree[at]
                .branches
                .entry(branch)
                .or_default()
                .iter()
                .find_map(|&(choice, node)| (arm == choice).then_some(node));
            at = child.unwrap_or_else(|| {
                let node = tree.len();
                tree[at]
                    .branches
                    .get_mut(&branch)
                    .unwrap()
                    .push((arm, node));
                tree.push(Arm::default());
                node
            });
        }
        tree[at].tones.push(tone);
    }
    let mut most = largest_arms(&tree, 0);
    most.sort_unstable();
    Some(most)
}

fn largest_arms(tree: &[Arm], at: usize) -> Vec<usize> {
    let mut tones = tree[at].tones.clone();
    for arms in tree[at].branches.values() {
        tones.extend(largest(
            arms.iter().map(|&(_, child)| largest_arms(tree, child)),
        ));
    }
    tones
}

fn largest(groups: impl Iterator<Item = Vec<usize>>) -> Vec<usize> {
    groups.fold(Vec::new(), |best, group| {
        if group.len() > best.len() {
            group
        } else {
            best
        }
    })
}

// Python's fallback for branch paths that do not form a tree. If neither
// relation partitions a component, count it conservatively as a whole.
fn split(tones: Vec<usize>, paths: &[Path]) -> Vec<usize> {
    if tones.len() < 2 {
        return tones;
    }
    let together = components(&tones, |a, b| !apart(&paths[a], &paths[b]));
    if together.len() > 1 {
        return largest(together.into_iter().map(|part| split(part, paths)));
    }
    let separate = components(&tones, |a, b| apart(&paths[a], &paths[b]));
    if separate.len() == 1 {
        return tones;
    }
    let mut counted: Vec<_> = separate
        .into_iter()
        .flat_map(|part| split(part, paths))
        .collect();
    counted.sort_unstable();
    counted
}

fn components(tones: &[usize], linked: impl Fn(usize, usize) -> bool) -> Vec<Vec<usize>> {
    let mut unseen: BTreeSet<_> = tones.iter().copied().collect();
    let mut parts = Vec::new();
    while let Some(first) = unseen.pop_first() {
        let mut part = vec![first];
        let mut next = 0;
        while let Some(&node) = part.get(next) {
            unseen.retain(|&other| {
                if linked(node, other) {
                    part.push(other);
                    false
                } else {
                    true
                }
            });
            next += 1;
        }
        part.sort_unstable();
        parts.push(part);
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::{Path, compatible_tones, nested};

    #[test]
    fn non_nested_branches_count_like_python() {
        #[derive(serde::Deserialize)]
        struct Case {
            tones: usize,
            paths: Vec<Path>,
            count: usize,
            playing: Vec<usize>,
        }

        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../../tests/parity/fixtures/shared_line_branches.json"
        ))
        .unwrap();
        let cases: Vec<Case> = serde_json::from_value(fixture["paths"].clone()).unwrap();
        for case in cases {
            let (final_path, prior_paths) = case.paths.split_last().unwrap();
            assert!(final_path.is_empty());
            let active: Vec<_> = (0..prior_paths.len()).collect();
            assert!(active.len() >= case.tones);
            assert!(nested(&active, &case.paths).is_none());

            let mut count = 0;
            let mut playing = Vec::new();
            for incoming in 0..case.paths.len() {
                let mut compatible = compatible_tones(0..incoming, incoming, &case.paths);
                if compatible.len() >= case.tones {
                    count += 1;
                    if playing.is_empty() {
                        compatible.push(incoming);
                        playing = compatible;
                    }
                }
            }
            assert_eq!((count, playing), (case.count, case.playing));
        }
    }
}
