// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use super::{ControllerProcessors, ControllerUsage, LinkUsage, ProcessorUsage, UsageReport};
use crate::{
    classical::emulation::LinkSelector,
    formatting::{PythonFloat, PythonGeneral, PythonOption, PythonString, PythonTuple},
};

impl fmt::Display for ControllerProcessors<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ControllerUsage(controller={}, model={}, processors={})",
            self.controller,
            PythonOption(self.model.map(PythonString)),
            PythonTuple(self.processors),
        )
    }
}

impl fmt::Display for ProcessorUsage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let configuration = self.processor_configuration().ok();
        let totals = self.static_cost().ok().flatten();
        write!(
            f,
            concat!(
                "ProcessorUsage(controller={}, index={}, processor={}, clock_ghz={}, ",
                "functions={}, op_count={}, state_bytes={}, calls_per_shot={}, ",
                "bytes_per_shot={}, peak_concurrent_calls={})",
            ),
            self.controller,
            self.processor,
            PythonOption(configuration),
            PythonFloat(self.clock_ghz),
            PythonTuple(&self.functions),
            PythonOption(totals.as_ref().map(|cost| cost.op_count)),
            PythonOption(totals.as_ref().map(|cost| cost.state_bytes)),
            PythonOption(self.calls_per_shot().ok()),
            PythonOption(self.bytes_per_shot().ok()),
            self.peak_concurrent_calls,
        )
    }
}

impl fmt::Display for ControllerUsage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_usage(f, true)
    }
}

impl ControllerUsage {
    pub(crate) fn write_usage(
        &self,
        f: &mut fmt::Formatter<'_>,
        show_violations: bool,
    ) -> fmt::Result {
        let violations = match self.violations() {
            Ok(violations) => violations,
            Err(error) => return write!(f, "Controller usage: {error}"),
        };
        let processors = self
            .processors
            .iter()
            .map(|row| (row.controller, row.controller_model.as_deref(), row));
        write_usage_table(
            f,
            processors,
            self.off_board_functions(),
            &self.links,
            &violations,
            show_violations,
        )
    }
}

impl fmt::Display for UsageReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let processors = self.controllers.iter().flat_map(|row| {
            row.processors
                .iter()
                .map(move |processor| (row.controller, row.model, processor))
        });
        write_usage_table(
            f,
            processors,
            self.off_board.iter().map(String::as_str),
            &self.links,
            &self.violations,
            true,
        )
    }
}

fn write_usage_table<'a>(
    f: &mut fmt::Formatter<'_>,
    processors: impl Iterator<Item = (usize, Option<&'a str>, &'a ProcessorUsage)>,
    off_board: impl Iterator<Item = &'a str>,
    links: &[LinkUsage],
    violations: &[String],
    show_violations: bool,
) -> fmt::Result {
    f.write_str(if violations.is_empty() {
        "Controller usage: within limits"
    } else {
        "Controller usage: over limits"
    })?;
    for (controller, model, processor) in processors {
        processor.write_table(f, controller, model)?;
    }
    let off_board = off_board.collect::<Vec<_>>();
    if !off_board.is_empty() {
        write!(f, "\nOff the processors: {}", off_board.join(", "))?;
    }
    if !links.is_empty() {
        write!(
            f,
            "\nLinks, per shot\n  {:<11} {:>5} {:>9} {:>9} {:>7}",
            "link", "calls", "slots", "largest B", "bytes"
        )?;
    }
    for link in links {
        let mut name = match link.selector() {
            LinkSelector::Name(name) => name.to_owned(),
            LinkSelector::Id(id) => id.to_string(),
        };
        if let Some(controller) = link.controller {
            name.push('@');
            name.push_str(&controller.to_string());
        }
        write!(
            f,
            "\n  {name:<11} {:>5} {:>4}/{:<4} {:>4}/{:<4} {:>7}",
            link.calls_per_shot,
            link.peak_slots_used,
            link.slots,
            link.largest_message_bytes,
            link.slot_bytes,
            link.bytes_per_shot,
        )?;
    }
    if show_violations && !violations.is_empty() {
        f.write_str("\nExceeds:")?;
        for violation in violations {
            write!(f, "\n  {violation}")?;
        }
    }
    Ok(())
}

impl ProcessorUsage {
    fn write_table(
        &self,
        f: &mut fmt::Formatter<'_>,
        controller: usize,
        model: Option<&str>,
    ) -> fmt::Result {
        write!(f, "\ncontroller {controller}")?;
        if let Some(model) = model.filter(|model| !model.is_empty()) {
            write!(f, " ({model})")?;
        }
        write!(
            f,
            ", processor {} at {} GHz (links: {})",
            self.processor,
            PythonGeneral(self.clock_ghz),
            self.configured_links.join(", "),
        )?;
        let cost = self.static_cost().map_err(|_| fmt::Error)?;
        let ops = budget(
            cost.map(|cost| cost.op_count),
            self.static_limits.max_ops_total,
            "",
        );
        let state = budget(
            cost.map(|cost| cost.state_bytes),
            self.static_limits.max_state_bytes_total,
            " B",
        );
        let calls = self.calls_per_shot().map_err(|_| fmt::Error)? as u128;
        let bytes = self.bytes_per_shot().map_err(|_| fmt::Error)? as u128;
        write!(
            f,
            "\n  in all: ops {ops}, state {state}, calls per shot {}, bytes per shot {}, at once {} / {}",
            budget(Some(calls), self.traffic_limits.max_calls_per_shot, ""),
            budget(Some(bytes), self.traffic_limits.max_bytes_per_shot, ""),
            self.peak_concurrent_calls,
            self.traffic_limits.max_concurrent_calls,
        )?;
        if !self.functions.is_empty() {
            write!(
                f,
                "\n  {:<24} {:>13} {:>13} {:>20} {:>5}",
                "function", "ops", "state B", "compute / budget", "calls"
            )?;
        }
        for function in &self.functions {
            let cost = function.static_cost.as_ref();
            let mut ops = budget(
                cost.map(|cost| cost.op_count.into()),
                self.static_limits.max_ops_per_function,
                "",
            );
            let state = budget(
                cost.map(|cost| cost.state_bytes),
                self.static_limits.max_state_bytes_per_function,
                "",
            );
            if cost.is_some_and(|cost| cost.unrolled) {
                ops.push_str(" unrolled");
            }
            let compute = match (cost, function.max_latency_ns) {
                (Some(cost), Some(limit)) => format!("{:.0} / {limit:.0} ns", cost.compute_ns),
                (Some(cost), None) => format!("{:.0} ns", cost.compute_ns),
                _ => "unknown".into(),
            };
            write!(
                f,
                "\n  {:<24} {ops:>13} {state:>13} {compute:>20} {:>5}",
                function.function, function.calls_per_shot
            )?;
        }
        Ok(())
    }
}

fn budget(value: Option<u128>, maximum: Option<u64>, unit: &str) -> String {
    match (value, maximum) {
        (Some(value), Some(maximum)) => format!("{value} / {maximum}{unit}"),
        (Some(value), None) => format!("{value}{unit}"),
        (None, _) => "unknown".into(),
    }
}
