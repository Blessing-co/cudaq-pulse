// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use serde_json::Value;

use super::{LineRole, Target, controller_lines, line_carriers};
use crate::formatting::PythonString;

impl Target {
    pub(crate) fn missing_named_line(
        &self,
        carrier: i64,
        role: LineRole,
        name: &str,
    ) -> Option<String> {
        let (function, role, field, declaration) = match role {
            LineRole::Drive => ("get_drive_line", "drive", "drive_lines", "DriveLine"),
            LineRole::Readout => (
                "get_readout_line",
                "readout",
                "readout_lines",
                "ReadoutLine",
            ),
        };
        let control = self.export_control_system();
        if control["controllers"].as_array().is_none_or(Vec::is_empty) {
            return None;
        }
        // A runtime slot lacks a physical carrier until the program is bound.
        let carrier = (carrier >= 0).then_some(carrier);
        let reaching: Vec<_> = carrier
            .into_iter()
            .flat_map(|carrier| {
                controller_lines(control, field)
                    .filter(move |line| line_carriers(line).any(|qudit| qudit == carrier))
            })
            .collect();
        let own = names(reaching.iter().copied());
        let known = names(controller_lines(control, field));
        if known.contains(name) {
            // Placement failures for a published name keep their existing diagnostic.
            return None;
        }
        let name = PythonString(name);
        let owner = carrier.map_or_else(
            || "the control system has no".to_owned(),
            |carrier| format!("qudit {carrier} has no"),
        );
        let mut message = format!("{function}(): {owner} {role} line named {name}");
        match (carrier, reaching.as_slice()) {
            (None, _) if known.is_empty() => message.push_str(&format!(
                "; a {role} line is named where it is declared, as {declaration}(0, name={name}), in the quantum system's control system"
            )),
            (Some(carrier), []) => message.push_str(&format!(
                "; no {role} line of the control system reaches qudit {carrier}"
            )),
            (Some(_), _) if !own.is_empty() => message.push_str(&format!(
                "; its {role} lines are named {}",
                quoted_names(&own)
            )),
            (Some(_), [first, ..]) => {
                message.push_str(&format!(
                    "; its {role} line has no name ({function}(q) takes it)"
                ));
                if known.is_empty() {
                    let carriers: Vec<_> = line_carriers(first).collect();
                    let argument = match carriers.as_slice() {
                        [carrier] => carrier.to_string(),
                        _ => format!("{carriers:?}"),
                    };
                    let broadcast = if first["broadcast"] == true {
                        ", broadcast=True"
                    } else {
                        ""
                    };
                    message.push_str(&format!(
                        "; a {role} line is named where it is declared, as {declaration}({argument}{broadcast}, name={name})"
                    ));
                }
            }
            (None, _) => {}
        }
        if !known.is_empty() && known != own {
            message.push_str(&format!(
                "; the control system's {role} lines are named {}",
                quoted_names(&known)
            ));
        }
        Some(message)
    }
}

fn names<'a>(lines: impl Iterator<Item = &'a Value>) -> BTreeSet<&'a str> {
    lines.filter_map(|line| line["name"].as_str()).collect()
}

fn quoted_names(names: &BTreeSet<&str>) -> String {
    names
        .iter()
        .map(|name| PythonString(name).to_string())
        .collect::<Vec<_>>()
        .join(", ")
}
