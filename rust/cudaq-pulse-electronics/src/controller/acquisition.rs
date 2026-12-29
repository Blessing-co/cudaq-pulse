// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use serde_json::{Value, json};

type ReturnDelayProblem = (&'static str, &'static str);

fn delay_ns(value: &Value) -> Result<f64, ReturnDelayProblem> {
    value
        .as_f64()
        .filter(|ns| ns.is_finite() && *ns >= 0.0)
        .ok_or(("", "return_delay_ns must be a finite time, 0 or more"))
}

#[doc(hidden)]
pub fn return_delays_ns(
    value: Option<&Value>,
    qudits: &[i64],
) -> Result<BTreeMap<i64, f64>, ReturnDelayProblem> {
    let mut delays: BTreeMap<_, _> = qudits.iter().map(|&qudit| (qudit, 0.0)).collect();
    match value {
        Some(Value::Object(values)) => {
            for (qudit, ns) in values {
                let qudit = qudit
                    .trim()
                    .parse::<i64>()
                    .map_err(|_| (".return_delay_ns", "is keyed by qudits"))?;
                let delay = delays.get_mut(&qudit).ok_or((
                    "",
                    "return_delay_ns must be keyed by the qudits the line reaches",
                ))?;
                *delay = delay_ns(ns)?;
            }
        }
        Some(value) => {
            let ns = delay_ns(value)?;
            delays.values_mut().for_each(|delay| *delay = ns);
        }
        None => {}
    }
    Ok(delays)
}

#[doc(hidden)]
pub fn return_delay_file_value(delays: &BTreeMap<i64, f64>) -> Option<Value> {
    let first = *delays.values().next()?;
    if delays.values().all(|&delay| delay == first) {
        return (first > 0.0).then(|| json!(first));
    }
    Some(json!(delays))
}
