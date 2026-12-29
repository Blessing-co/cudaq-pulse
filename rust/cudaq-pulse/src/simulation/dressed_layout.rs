// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, fmt};

use crate::formatting::PythonGeneral;

/// The simulated subset cannot exactly match its whole-system dressed frequencies.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/simulation/DressedLayoutWarning.md")]
pub struct DressedLayoutWarning(String);

impl fmt::Display for DressedLayoutWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl DressedLayoutWarning {
    pub(super) fn new(missing: &BTreeSet<i64>, neighbors: &BTreeSet<i64>, error_hz: f64) -> Self {
        let (verb, pronoun, frequency, accuracy) = if missing.len() == 1 {
            ("is", "it", "frequency it has", "it is")
        } else {
            ("are", "them", "frequencies they have", "they are")
        };
        let missing = listed(missing);
        let neighbors = listed(neighbors);
        let error_khz = PythonGeneral(error_hz / 1e3);
        Self(format!(
            "simulate: {missing} {verb} so near resonance that, simulated without {neighbors}, \
             no frequencies give {pronoun} the dressed {frequency} on the whole quantum system: \
             {accuracy} simulated up to {error_khz:.3} kHz from {pronoun}. Simulate \
             {neighbors} too to have {pronoun} exactly."
        ))
    }
}

fn listed(qudits: &BTreeSet<i64>) -> String {
    let noun = if qudits.len() == 1 { "qudit" } else { "qudits" };
    let indices = qudits
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!("{noun} {indices}")
}
