// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use super::{CollapseEntry, CollapseOperator, ensemble::invalid};
use crate::{
    Error,
    system::{noise_coordinates, pair_text},
};

type Pair = [i64; 2];
type Rates = BTreeMap<Pair, f64>;
type Graph = BTreeMap<i64, Vec<i64>>;

pub(super) struct TransitionOperator {
    carrier: i64,
    entries: Vec<CollapseEntry>,
}

impl TransitionOperator {
    pub(super) fn borrowed(&self) -> CollapseOperator<'_> {
        CollapseOperator {
            carrier: self.carrier,
            entries: &self.entries,
        }
    }
}

pub(super) fn operators(
    carrier: i64,
    levels: i64,
    decay: Option<&Value>,
    coherence: Option<&Value>,
    explicit_t1_ns: f64,
    thermal: f64,
) -> Result<Vec<TransitionOperator>, Error> {
    let mut operators = Vec::new();
    let mut out_rates = BTreeMap::new();
    if let Some(decay) = decay {
        for ([from, to], rate) in parse_rates(decay, carrier, false)? {
            *out_rates.entry(from).or_insert(0.0) += rate;
            if from >= levels {
                continue;
            }
            if to >= levels {
                return Err(invalid(format!(
                    "physical carrier {carrier} decays from level {from} to level {to}, which is outside its {levels} simulated levels"
                )));
            }
            operators.push(TransitionOperator {
                carrier,
                entries: vec![CollapseEntry {
                    row: to,
                    column: from,
                    amplitude: rate.sqrt(),
                }],
            });
        }
    } else if coherence.is_some() && explicit_t1_ns > 0.0 {
        // A scalar override uses the native ladder's downward and thermal
        // upward rates when removing relaxation from the stated coherences.
        for level in 0..levels {
            let down = level as f64 * (1.0 - thermal);
            let up = if level + 1 < levels {
                (level + 1) as f64 * thermal
            } else {
                0.0
            };
            out_rates.insert(level, (down + up) / explicit_t1_ns);
        }
    }
    if let Some(coherence) = coherence {
        let mut pure = BTreeMap::new();
        for (pair @ [a, b], rate) in parse_rates(coherence, carrier, true)? {
            let relaxation =
                0.5 * (out_rates.get(&a).unwrap_or(&0.0) + out_rates.get(&b).unwrap_or(&0.0));
            if rate < relaxation * (1.0 - 1e-12) {
                return Err(invalid(format!(
                    "physical carrier {carrier} states a T2 for levels {pair:?} longer than their decay rates allow"
                )));
            }
            pure.insert(pair, (rate - relaxation).max(0.0));
        }
        add_dephasing(carrier, levels, &pure, &mut operators)?;
    }
    Ok(operators)
}

fn parse_rates(value: &Value, carrier: i64, coherence: bool) -> Result<Rates, Error> {
    let name = if coherence { "T2" } else { "T1" };
    let fields = value.as_object().ok_or_else(|| {
        invalid(format!(
            "physical carrier {carrier} must state {name} per transition"
        ))
    })?;
    let mut rates = Rates::new();
    for (key, time) in fields {
        let pair = pair_text(key)
            .filter(|[lower, upper]| !coherence || lower < upper)
            .ok_or_else(|| {
                invalid(format!(
                    "invalid {name} level pair {key:?} on carrier {carrier}"
                ))
            })?;
        let time = time
            .as_f64()
            .filter(|&time| time.is_finite() && time > 0.0)
            .ok_or_else(|| {
                invalid(format!(
                    "{name} level pair {key:?} on carrier {carrier} needs a positive finite time"
                ))
            })?;
        let rate = 1.0 / (time * 1.0e3);
        if !rate.is_finite() || rates.insert(pair, rate).is_some() {
            return Err(invalid(format!(
                "invalid or repeated {name} rate for level pair {pair:?} on carrier {carrier}"
            )));
        }
    }
    Ok(rates)
}

fn add_dephasing(
    carrier: i64,
    levels: i64,
    pure: &Rates,
    operators: &mut Vec<TransitionOperator>,
) -> Result<(), Error> {
    let mut graph = Graph::new();
    for &[a, b] in pure.keys() {
        graph.entry(a).or_default().push(b);
        graph.entry(b).or_default().push(a);
    }
    for block in blocks(&graph) {
        let group: Vec<_> = block
            .iter()
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let points = block_points(carrier, &group, pure)?;
        let edges: BTreeSet<_> = block.into_iter().collect();
        let mut attachment = BTreeMap::new();
        for (index, &level) in group.iter().enumerate() {
            let mut pending = vec![level];
            while let Some(level) = pending.pop() {
                if attachment.contains_key(&level) {
                    continue;
                }
                attachment.insert(level, index);
                for &next in &graph[&level] {
                    if !edges.contains(&ordered_pair(level, next))
                        && !attachment.contains_key(&next)
                    {
                        pending.push(next);
                    }
                }
            }
        }
        for points in points {
            let diagonal: Vec<_> = (0..levels)
                .map(|level| attachment.get(&level).map_or(0.0, |&row| points[row]))
                .collect();
            if diagonal.windows(2).all(|pair| pair[0] == pair[1]) {
                continue;
            }
            operators.push(TransitionOperator {
                carrier,
                entries: (0..levels)
                    .zip(diagonal)
                    .filter(|&(_, amplitude)| amplitude != 0.0)
                    .map(|(level, amplitude)| CollapseEntry {
                        row: level,
                        column: level,
                        amplitude,
                    })
                    .collect(),
            });
        }
    }
    Ok(())
}

fn block_points(carrier: i64, group: &[i64], pure: &Rates) -> Result<Vec<Vec<f64>>, Error> {
    let mut distances = vec![vec![0.0; group.len()]; group.len()];
    for (i, &a) in group.iter().enumerate() {
        for (j, &b) in group.iter().enumerate().skip(i + 1) {
            let rate = pure.get(&[a, b]).ok_or_else(|| invalid(format!(
                "physical carrier {carrier} must state every pair in the correlated T2 group {group:?}"
            )))?;
            distances[i][j] = 2.0 * rate;
            distances[j][i] = distances[i][j];
        }
    }
    noise_coordinates(&distances)
        .map_err(|error| invalid(error.to_string()))?
        .ok_or_else(|| {
            invalid(format!(
                "physical carrier {carrier} has incompatible T2 rates in the group {group:?}"
            ))
        })
}

fn ordered_pair(a: i64, b: i64) -> Pair {
    [a.min(b), a.max(b)]
}

struct Search {
    carrier: i64,
    parent: Option<i64>,
    next: usize,
    low: usize,
}

// Tarjan edge blocks. Each bridge describes independent noise, and each
// biconnected block describes a jointly specified group of levels.
fn blocks(graph: &Graph) -> Vec<Vec<Pair>> {
    let mut visited = BTreeMap::new();
    let mut edges = Vec::new();
    let mut blocks = Vec::new();
    for &root in graph.keys() {
        let time = visited.len();
        if visited.contains_key(&root) {
            continue;
        }
        visited.insert(root, time);
        let mut stack = vec![Search {
            carrier: root,
            parent: None,
            next: 0,
            low: time,
        }];
        while let Some(current) = stack.last_mut() {
            let here = current.carrier;
            if let Some(&next) = graph[&here].get(current.next) {
                current.next += 1;
                let time = visited.len();
                if let Some(&seen) = visited.get(&next) {
                    if Some(next) != current.parent && seen < visited[&here] {
                        current.low = current.low.min(seen);
                        edges.push(ordered_pair(here, next));
                    }
                } else {
                    visited.insert(next, time);
                    edges.push(ordered_pair(here, next));
                    stack.push(Search {
                        carrier: next,
                        parent: Some(here),
                        next: 0,
                        low: time,
                    });
                }
            } else {
                let completed = stack.pop().expect("an active search");
                if let Some(parent) = stack.last_mut() {
                    parent.low = parent.low.min(completed.low);
                    if completed.low >= visited[&parent.carrier] {
                        let bridge = ordered_pair(parent.carrier, completed.carrier);
                        let mut block = Vec::new();
                        while let Some(edge) = edges.pop() {
                            block.push(edge);
                            if edge == bridge {
                                break;
                            }
                        }
                        blocks.push(block);
                    }
                }
            }
        }
    }
    blocks
}
