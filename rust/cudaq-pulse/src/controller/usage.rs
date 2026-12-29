// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use serde::Deserialize;
use serde_json::Value;

use super::{FunctionCost, OpClass, OpCounts, OpCycles, Processor, ProcessorError};
use crate::{
    Error, Scheduled, Target,
    classical::emulation::LinkSelector,
    export::{CallManifest, ControllerCall, ManifestFunction},
    formatting::{PythonFloat, PythonGeneral, PythonOption, PythonString},
    wire::HEADER_BYTES,
};

mod display;

/// Executed operation paths for one function in the call manifest.
#[derive(Clone, Copy, Debug)]
pub struct OperationObservations<'a> {
    /// Function name as it appears in the program's call manifest.
    pub function: &'a str,
    /// Operation counts measured for each observed execution path.
    pub paths: &'a [OpCounts],
}

/// Scheduled classical traffic and measured paths through Rust callbacks.
///
/// Use [`UsageReport`] to assemble a report from existing rows and supplied diagnostics.
#[derive(Clone, Debug, Default, PartialEq)]
#[doc = include_str!("../python_links/controller/ControllerUsage.md")]
pub struct ControllerUsage {
    /// Traffic and slot usage for each link instance with scheduled calls.
    #[doc = include_str!("../python_links/controller/ControllerUsage/links.md")]
    pub links: Vec<LinkUsage>,
    /// Function usage grouped by the assigned controller and processor.
    pub processors: Vec<ProcessorUsage>,
    /// Calls whose link has no resolved processor assignment.
    pub off_board: Vec<FunctionUsage>,
}

impl ControllerUsage {
    /// Processor reports grouped by controller in target order.
    #[doc = include_str!("../python_links/controller/ControllerUsage/controllers.md")]
    pub fn controllers(&self) -> impl Iterator<Item = ControllerProcessors<'_>> {
        self.processors
            .chunk_by(|left, right| left.controller == right.controller)
            .map(|processors| ControllerProcessors {
                controller: processors[0].controller,
                model: processors[0].controller_model.as_deref(),
                processors,
            })
    }

    /// Names of the functions that run without an assigned processor.
    #[doc = include_str!("../python_links/controller/ControllerUsage/off_board_functions.md")]
    pub fn off_board_functions(&self) -> impl Iterator<Item = &str> {
        let mut seen = BTreeSet::new();
        self.off_board.iter().filter_map(move |row| {
            let name = row.function.as_str();
            seen.insert(name).then_some(name)
        })
    }

    /// Numeric link and processor limits exceeded by the schedule and supplied summaries.
    /// Link slots precede link bytes. Each processor then reports every function's
    /// operation, state, and latency limits, followed by processor operation and
    /// state totals, calls per shot, bytes per shot, and concurrency.
    #[doc = include_str!("../python_links/controller/ControllerUsage/limits_exceeded.md")]
    pub fn limits_exceeded(&self) -> Result<Vec<LimitExceeded>, Error> {
        let mut exceeded: Vec<_> = self.link_limits_exceeded().collect();
        for processor in &self.processors {
            processor.append_static_limits_exceeded(&mut exceeded)?;
            exceeded.extend(processor.traffic_limits_exceeded()?);
        }
        Ok(exceeded)
    }

    /// Limits exceeded by the scheduled link traffic.
    pub fn link_limits_exceeded(&self) -> impl Iterator<Item = LimitExceeded> + '_ {
        self.links.iter().flat_map(LinkUsage::limits_exceeded)
    }

    /// Processor limits exceeded by scheduled call counts, wire traffic, or concurrency.
    pub fn processor_traffic_limits_exceeded(&self) -> Result<Vec<LimitExceeded>, Error> {
        let mut exceeded = Vec::new();
        for processor in &self.processors {
            exceeded.extend(processor.traffic_limits_exceeded()?);
        }
        Ok(exceeded)
    }

    /// Numeric processor limits exceeded by the supplied function summaries.
    /// Processor totals are evaluated when every assigned function has a summary.
    pub fn processor_static_limits_exceeded(&self) -> Result<Vec<LimitExceeded>, Error> {
        let mut exceeded = Vec::new();
        for processor in &self.processors {
            processor.append_static_limits_exceeded(&mut exceeded)?;
        }
        Ok(exceeded)
    }

    /// Unsupported operations and fixed-cost restrictions found in the supplied summaries.
    pub fn processor_static_violations(&self) -> Vec<String> {
        let mut violations = Vec::new();
        for processor in &self.processors {
            processor.append_static_violations(&mut violations);
        }
        violations
    }

    /// Numeric and source diagnostics in controller usage report order.
    #[doc = include_str!("../python_links/controller/ControllerUsage/violations.md")]
    pub fn violations(&self) -> Result<Vec<String>, Error> {
        let mut violations = Vec::new();
        for link in &self.links {
            link.append_violations(&mut violations);
        }
        for processor in &self.processors {
            processor.append_violations(&mut violations)?;
        }
        Ok(violations)
    }

    /// Whether the available schedule and static summaries fit the reported limits.
    #[doc = include_str!("../python_links/controller/ControllerUsage/within_limits.md")]
    pub fn within_limits(&self) -> Result<bool, Error> {
        Ok(self.violations()?.is_empty())
    }
}

/// Processor reports for a controller of the target.
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc = include_str!("../python_links/controller/ControllerProcessors.md")]
pub struct ControllerProcessors<'a> {
    /// Index of the controller in the target.
    #[doc = include_str!("../python_links/controller/ControllerProcessors/controller.md")]
    pub controller: usize,
    /// Model name configured for the controller.
    #[doc = include_str!("../python_links/controller/ControllerProcessors/model.md")]
    pub model: Option<&'a str>,
    /// Processors configured on this controller, in target order.
    #[doc = include_str!("../python_links/controller/ControllerProcessors/processors.md")]
    pub processors: &'a [ProcessorUsage],
}

/// A standalone controller usage report assembled from supplied rows and diagnostics.
///
/// Controller rows can borrow processor records from a computed [`ControllerUsage`].
/// The text and numeric diagnostics are retained in the order supplied.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UsageReport<'a> {
    /// Controller rows in report order.
    pub controllers: Vec<ControllerProcessors<'a>>,
    /// Names of the functions running without an assigned processor.
    pub off_board: Vec<String>,
    /// Text of the observed limit violations.
    pub violations: Vec<String>,
    /// Structured records for the numeric limits exceeded.
    pub exceeded: Vec<LimitExceeded>,
    /// Traffic and slot usage for the reported links.
    pub links: Vec<LinkUsage>,
}

impl UsageReport<'_> {
    /// Whether the report has no text violations.
    pub fn within_limits(&self) -> bool {
        self.violations.is_empty()
    }
}

/// A numeric controller or link limit exceeded by a program.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/controller/LimitExceeded.md")]
pub struct LimitExceeded {
    /// Function, processor, or link instance that exceeded the limit.
    #[doc = include_str!("../python_links/controller/LimitExceeded/location.md")]
    pub location: String,
    /// Name of the configuration field defining the limit.
    #[doc = include_str!("../python_links/controller/LimitExceeded/limit.md")]
    pub limit: String,
    /// Measured or estimated resource requirement.
    #[doc = include_str!("../python_links/controller/LimitExceeded/value.md")]
    pub value: f64,
    /// Largest allowed resource requirement.
    #[doc = include_str!("../python_links/controller/LimitExceeded/most.md")]
    pub most: f64,
    /// Unit shared by the required and allowed amounts.
    #[doc = include_str!("../python_links/controller/LimitExceeded/unit.md")]
    pub unit: String,
}

impl fmt::Display for LimitExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LimitExceeded(where={}, limit={}, value=",
            PythonString(&self.location),
            PythonString(&self.limit),
        )?;
        write_limit_value(f, self.value, &self.unit)?;
        f.write_str(", most=")?;
        write_limit_value(f, self.most, &self.unit)?;
        write!(f, ", unit={})", PythonString(&self.unit))
    }
}

fn write_limit_value(f: &mut fmt::Formatter<'_>, value: f64, unit: &str) -> fmt::Result {
    if unit != "ns" && value.fract() == 0.0 {
        write!(f, "{value:.0}")
    } else {
        fmt::Display::fmt(&PythonFloat(value), f)
    }
}

impl LimitExceeded {
    /// Amount by which the resource requirement exceeds the limit.
    #[doc = include_str!("../python_links/controller/LimitExceeded/over.md")]
    pub fn over(&self) -> f64 {
        self.value - self.most
    }
}

#[derive(Clone, Copy)]
struct ExceededCount {
    limit: &'static str,
    value: u128,
    most: u128,
    unit: &'static str,
}

impl ExceededCount {
    fn record(self, location: String) -> LimitExceeded {
        LimitExceeded {
            location,
            limit: self.limit.to_owned(),
            value: self.value as f64,
            most: self.most as f64,
            unit: self.unit.to_owned(),
        }
    }

    fn message(self, detail: String) -> String {
        format!("{detail}: {} {} over", self.value - self.most, self.unit)
    }
}

fn over_budget<const N: usize>(
    bounds: [(&'static str, u128, Option<u128>, &'static str); N],
) -> impl Iterator<Item = ExceededCount> {
    bounds.into_iter().filter_map(|(limit, value, most, unit)| {
        let most = most?;
        (value > most).then_some(ExceededCount {
            limit,
            value,
            most,
            unit,
        })
    })
}

/// Requests, replies, and reservations for one link or controller instance.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/controller/LinkUsage.md")]
pub struct LinkUsage {
    /// Link ID recorded in the call manifest.
    pub link: i64,
    /// Link name when the control system assigns one.
    pub name: Option<String>,
    /// Controller instance for calls on this link, when recorded.
    #[doc = include_str!("../python_links/controller/LinkUsage/controller.md")]
    pub controller: Option<usize>,
    /// Number of scheduled calls on the link in one shot.
    #[doc = include_str!("../python_links/controller/LinkUsage/calls_per_shot.md")]
    pub calls_per_shot: usize,
    /// Sum of the scheduled submit durations in controller clock cycles.
    pub busy_cycles: i64,
    /// Maximum concurrent slot reservations, from submit until the answer is due
    /// with a minimum reservation of one cycle.
    #[doc = include_str!("../python_links/controller/LinkUsage/peak_slots_used.md")]
    pub peak_slots_used: i64,
    /// Number of slots configured for the link.
    #[doc = include_str!("../python_links/controller/LinkUsage/slots.md")]
    pub slots: usize,
    /// Largest request or answer size in bytes among calls on this link.
    #[doc = include_str!("../python_links/controller/LinkUsage/largest_message_bytes.md")]
    pub largest_message_bytes: usize,
    /// Capacity of one configured link slot in bytes.
    #[doc = include_str!("../python_links/controller/LinkUsage/slot_bytes.md")]
    pub slot_bytes: usize,
    /// Sum of request and answer sizes for every scheduled call in one shot.
    #[doc = include_str!("../python_links/controller/LinkUsage/bytes_per_shot.md")]
    pub bytes_per_shot: usize,
    /// Smallest difference between an answer's first use and its due cycle,
    /// when at least one call has a known first-use cycle.
    pub min_slack_cycles: Option<i64>,
}

impl fmt::Display for LinkUsage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LinkUsage(link=")?;
        match self.selector() {
            LinkSelector::Name(name) => write!(f, "{}", PythonString(name))?,
            LinkSelector::Id(id) => write!(f, "{id}")?,
        }
        write!(
            f,
            ", calls_per_shot={}, peak_slots_used={}, slots={}, largest_message_bytes={}, \
             slot_bytes={}, bytes_per_shot={}, controller={})",
            self.calls_per_shot,
            self.peak_slots_used,
            self.slots,
            self.largest_message_bytes,
            self.slot_bytes,
            self.bytes_per_shot,
            PythonOption(self.controller),
        )
    }
}

impl LinkUsage {
    /// The configured name of this link, or its numeric ID when unnamed.
    #[doc = include_str!("../python_links/controller/LinkUsage/selector.md")]
    pub fn selector(&self) -> LinkSelector<'_> {
        self.name
            .as_deref()
            .map_or(LinkSelector::Id(self.link), LinkSelector::Name)
    }

    fn limits_exceeded(&self) -> impl Iterator<Item = LimitExceeded> + '_ {
        self.exceeded_counts()
            .map(move |count| count.record(self.label()))
    }

    fn label(&self) -> String {
        let link = match self.selector() {
            LinkSelector::Id(id) => id.to_string(),
            LinkSelector::Name(name) => PythonString(name).to_string(),
        };
        match self.controller {
            Some(index) => format!("link {link} on controllers[{index}]"),
            None => format!("link {link}"),
        }
    }

    fn exceeded_counts(&self) -> impl Iterator<Item = ExceededCount> {
        over_budget([
            (
                "slots",
                self.peak_slots_used.max(0) as u128,
                Some(self.slots as u128),
                "requests",
            ),
            (
                "slot_bytes",
                self.largest_message_bytes as u128,
                Some(self.slot_bytes as u128),
                "bytes",
            ),
        ])
    }

    fn append_violations(&self, violations: &mut Vec<String>) {
        let label = self.label();
        for count in self.exceeded_counts() {
            let ExceededCount { value, most, .. } = count;
            let detail = if count.limit == "slots" {
                format!("{label} holds {value} requests at once; it has {most} slots")
            } else {
                format!("{label} carries a {value}-byte message; its slots hold {most}")
            };
            violations.push(count.message(detail));
        }
    }
}

/// Limits that can be measured directly from a processor's scheduled traffic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProcessorTrafficLimits {
    /// Allowed calls per shot, or no bound when `None`.
    #[doc = include_str!("../python_links/controller/ProcessorTrafficLimits/max_calls_per_shot.md")]
    pub max_calls_per_shot: Option<u64>,
    /// Allowed bytes across requests and replies per shot, or no bound when `None`.
    #[doc = include_str!("../python_links/controller/ProcessorTrafficLimits/max_bytes_per_shot.md")]
    pub max_bytes_per_shot: Option<u64>,
    /// Allowed simultaneous calls in flight on the processor.
    #[doc = include_str!("../python_links/controller/ProcessorTrafficLimits/max_concurrent_calls.md")]
    pub max_concurrent_calls: u64,
}

/// Limits on stored operations and state of classical functions assigned to a processor.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ProcessorStaticLimits {
    /// Allowed stored operations per function, or no bound when `None`.
    #[doc = include_str!("../python_links/controller/ProcessorStaticLimits/max_ops_per_function.md")]
    pub max_ops_per_function: Option<u64>,
    /// Allowed stored operations across a processor's functions.
    #[doc = include_str!("../python_links/controller/ProcessorStaticLimits/max_ops_total.md")]
    pub max_ops_total: Option<u64>,
    /// Allowed bytes of inputs, outputs, and scalar locals per function.
    #[doc = include_str!("../python_links/controller/ProcessorStaticLimits/max_state_bytes_per_function.md")]
    pub max_state_bytes_per_function: Option<u64>,
    /// Allowed state bytes across a processor's functions.
    #[doc = include_str!("../python_links/controller/ProcessorStaticLimits/max_state_bytes_total.md")]
    pub max_state_bytes_total: Option<u64>,
}

/// Total static resource costs of the functions assigned to one processor.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StaticProcessorCost {
    /// Operations stored across all distinct assigned functions.
    #[doc = include_str!("../python_links/controller/StaticProcessorCost/op_count.md")]
    pub op_count: u128,
    /// Bytes held across the inputs, outputs, and locals of the assigned functions.
    #[doc = include_str!("../python_links/controller/StaticProcessorCost/state_bytes.md")]
    pub state_bytes: u128,
}

/// Functions scheduled on a processor, with observed compute costs when supplied.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/controller/ProcessorUsage.md")]
pub struct ProcessorUsage {
    /// Index into the target's controllers.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/controller.md")]
    pub controller: usize,
    /// Model name configured for the controller, when supplied.
    pub controller_model: Option<String>,
    /// Index into the controller's processors.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/processor.md")]
    pub processor: usize,
    /// Names or numeric IDs of links configured for the processor, in order.
    pub configured_links: Vec<String>,
    /// Processor clock frequency in GHz used to convert cycles to nanoseconds.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/clock_ghz.md")]
    pub clock_ghz: f64,
    /// Classical functions with calls assigned to this processor.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/functions.md")]
    pub functions: Vec<FunctionUsage>,
    /// Largest number of assigned calls in flight at the same cycle.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/peak_concurrent_calls.md")]
    pub peak_concurrent_calls: i64,
    /// Bounds on the number of calls, bytes, and concurrent requests.
    pub traffic_limits: ProcessorTrafficLimits,
    /// Bounds on the operations and state held by assigned functions.
    pub static_limits: ProcessorStaticLimits,
    /// Operation classes the processor cannot execute.
    pub unsupported_operations: Vec<OpClass>,
    /// Require a static analysis without source feasibility violations.
    pub fixed_cost_only: bool,
    configuration: Value,
}

impl ProcessorUsage {
    fn from_config(
        controller_index: usize,
        processor: usize,
        controller: &Value,
        settings: &Value,
        program_clock_ghz: f64,
    ) -> Self {
        Self {
            controller: controller_index,
            controller_model: controller["limits"]["model"].as_str().map(str::to_owned),
            processor,
            configured_links: settings["links"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|link| {
                    link.as_str()
                        .map(str::to_owned)
                        .or_else(|| link.as_u64().map(|id| id.to_string()))
                })
                .collect(),
            clock_ghz: settings["clock_ghz"]
                .as_f64()
                .or_else(|| controller["limits"]["clock_ghz"].as_f64())
                .unwrap_or(program_clock_ghz),
            functions: Vec::new(),
            peak_concurrent_calls: 0,
            traffic_limits: ProcessorTrafficLimits {
                max_calls_per_shot: settings["max_calls_per_shot"].as_u64(),
                max_bytes_per_shot: settings["max_bytes_per_shot"].as_u64(),
                max_concurrent_calls: settings["max_concurrent_calls"].as_u64().unwrap_or(1),
            },
            static_limits: ProcessorStaticLimits {
                max_ops_per_function: settings["max_ops_per_function"].as_u64(),
                max_ops_total: settings["max_ops_total"].as_u64(),
                max_state_bytes_per_function: settings["max_state_bytes_per_function"].as_u64(),
                max_state_bytes_total: settings["max_state_bytes_total"].as_u64(),
            },
            unsupported_operations: settings["unsupported"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|value| OpClass::from_name(value.as_str()?))
                .collect(),
            fixed_cost_only: settings["fixed_cost_only"].as_bool().unwrap_or_default(),
            configuration: settings.clone(),
        }
    }

    /// Read the processor configuration carried by this report.
    ///
    /// The configuration retains link selector types, clock overrides, operation
    /// costs, and dispatch keys. It is validated when read so a report from a
    /// manually supplied compile target can still describe its scheduled traffic.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/processor_configuration.md")]
    pub fn processor_configuration(&self) -> Result<Processor, ProcessorError> {
        Processor::from_dict(&self.configuration)
    }

    /// Total calls to functions assigned to this processor in one shot.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/calls_per_shot.md")]
    pub fn calls_per_shot(&self) -> Result<usize, Error> {
        self.functions
            .iter()
            .try_fold(0_usize, |total, row| total.checked_add(row.calls_per_shot))
            .ok_or(OVERFLOW)
    }

    /// Total bytes of all requests and answers on this processor in one shot.
    #[doc = include_str!("../python_links/controller/ProcessorUsage/bytes_per_shot.md")]
    pub fn bytes_per_shot(&self) -> Result<usize, Error> {
        self.functions
            .iter()
            .try_fold(0_usize, |total, row| {
                let requests = row.request_bytes.checked_mul(row.calls_per_shot)?;
                let answers = row.answer_bytes.checked_mul(row.calls_per_shot)?;
                total.checked_add(requests)?.checked_add(answers)
            })
            .ok_or(OVERFLOW)
    }

    /// Total operations and state, when every assigned function has a static summary.
    pub fn static_cost(&self) -> Result<Option<StaticProcessorCost>, Error> {
        let mut total = StaticProcessorCost::default();
        for function in self.distinct_functions() {
            let Some(cost) = &function.static_cost else {
                return Ok(None);
            };
            total.op_count = total
                .op_count
                .checked_add(u128::from(cost.op_count))
                .ok_or(OVERFLOW)?;
            total.state_bytes = total
                .state_bytes
                .checked_add(cost.state_bytes)
                .ok_or(OVERFLOW)?;
        }
        Ok(Some(total))
    }

    /// Whether the processor can execute a rolled loop.
    pub fn supports_loops(&self) -> bool {
        !self.unsupported_operations.contains(&OpClass::Loop)
    }

    fn distinct_functions(&self) -> impl Iterator<Item = &FunctionUsage> {
        let mut seen = BTreeSet::new();
        self.functions
            .iter()
            .filter(move |row| seen.insert(row.function.as_str()))
    }

    fn label(&self) -> String {
        let processor = self.processor;
        let controller = self.controller;
        match self
            .controller_model
            .as_deref()
            .filter(|name| !name.is_empty())
        {
            Some(model) => {
                format!("processors[{processor}] of controllers[{controller}] ({model})")
            }
            None => format!("processors[{processor}] of controllers[{controller}]"),
        }
    }

    fn traffic_limits_exceeded(&self) -> Result<impl Iterator<Item = LimitExceeded> + '_, Error> {
        Ok(self
            .traffic_exceeded_counts()?
            .map(move |count| count.record(self.label())))
    }

    fn traffic_exceeded_counts(&self) -> Result<impl Iterator<Item = ExceededCount>, Error> {
        Ok(over_budget([
            (
                "max_calls_per_shot",
                self.calls_per_shot()? as u128,
                self.traffic_limits.max_calls_per_shot.map(u128::from),
                "calls",
            ),
            (
                "max_bytes_per_shot",
                self.bytes_per_shot()? as u128,
                self.traffic_limits.max_bytes_per_shot.map(u128::from),
                "bytes",
            ),
            (
                "max_concurrent_calls",
                self.peak_concurrent_calls.max(0) as u128,
                Some(u128::from(self.traffic_limits.max_concurrent_calls)),
                "calls",
            ),
        ]))
    }

    fn function_exceeded_counts(
        &self,
        cost: &StaticFunctionCost,
    ) -> impl Iterator<Item = ExceededCount> {
        over_budget([
            (
                "max_ops_per_function",
                u128::from(cost.op_count),
                self.static_limits.max_ops_per_function.map(u128::from),
                "operations",
            ),
            (
                "max_state_bytes_per_function",
                cost.state_bytes,
                self.static_limits
                    .max_state_bytes_per_function
                    .map(u128::from),
                "bytes",
            ),
        ])
    }

    fn total_exceeded_counts(&self) -> Result<impl Iterator<Item = ExceededCount>, Error> {
        Ok(self.static_cost()?.into_iter().flat_map(move |total| {
            over_budget([
                (
                    "max_ops_total",
                    total.op_count,
                    self.static_limits.max_ops_total.map(u128::from),
                    "operations",
                ),
                (
                    "max_state_bytes_total",
                    total.state_bytes,
                    self.static_limits.max_state_bytes_total.map(u128::from),
                    "bytes",
                ),
            ])
        }))
    }

    fn append_static_limits_exceeded(
        &self,
        exceeded: &mut Vec<LimitExceeded>,
    ) -> Result<(), Error> {
        for row in self.distinct_functions() {
            let Some(cost) = &row.static_cost else {
                continue;
            };
            exceeded.extend(
                self.function_exceeded_counts(cost)
                    .map(|count| count.record(row.function.clone())),
            );
            if let Some(most) = row.exceeded_latency() {
                exceeded.push(LimitExceeded {
                    location: row.function.clone(),
                    limit: "max_latency_ns".to_owned(),
                    value: cost.compute_ns,
                    most,
                    unit: "ns".to_owned(),
                });
            }
        }
        exceeded.extend(
            self.total_exceeded_counts()?
                .map(|count| count.record(self.label())),
        );
        Ok(())
    }

    fn append_function_feasibility(
        &self,
        name: &str,
        cost: &FunctionCost,
        processor: &str,
        violations: &mut Vec<String>,
    ) {
        for class in &self.unsupported_operations {
            if *class != OpClass::Loop
                && let Some(source) = cost.uses.get(class)
            {
                violations.push(format!(
                    "{name} uses {class} ({source}), which {processor} does not support"
                ));
            }
        }
        let reasons = &cost.violations;
        if self.fixed_cost_only && !reasons.is_empty() {
            let shown = reasons.len().min(4);
            let remaining = reasons.len() - shown;
            let suffix = if remaining > 0 {
                format!(" (and {remaining} more)")
            } else {
                String::new()
            };
            violations.push(format!(
                "{name} is not fixed-cost, which {processor} runs only: {}{suffix}",
                reasons[..shown].join("; ")
            ));
        }
    }

    fn append_static_violations(&self, violations: &mut Vec<String>) {
        let label = self.label();
        for row in self.distinct_functions() {
            if let Some(usage) = &row.static_cost {
                self.append_function_feasibility(&row.function, &usage.cost, &label, violations);
            }
        }
    }

    fn append_violations(&self, violations: &mut Vec<String>) -> Result<(), Error> {
        let label = self.label();
        for row in self.distinct_functions() {
            let Some(cost) = &row.static_cost else {
                continue;
            };
            let name = &row.function;
            self.append_function_feasibility(name, &cost.cost, &label, violations);
            for count in self.function_exceeded_counts(cost) {
                let ExceededCount {
                    limit, value, most, ..
                } = count;
                let detail = if limit == "max_ops_per_function" {
                    let unrolling = if cost.unrolled {
                        format!(" with its loops unrolled ({label} does not support 'loop')")
                    } else {
                        String::new()
                    };
                    format!(
                        "{name} holds {value} operations{unrolling}; {label} holds {most} per function ({limit})"
                    )
                } else {
                    let locals = cost.cost.local_count;
                    format!(
                        "{name} needs {value} bytes of state (arguments, results and {locals} locals); {label} holds {most} per function ({limit})"
                    )
                };
                violations.push(count.message(detail));
            }
            if let Some(most) = row.exceeded_latency() {
                let ns = cost.compute_ns;
                let cycles = cost.compute_cycles;
                let over = ns - most;
                violations.push(format!(
                    "{name} computes for about {ns:.0} ns on {label} ({cycles} cycles on its longest path), beyond its max_latency_ns={}: {over:.0} ns over",
                    PythonGeneral(most)
                ));
            }
        }
        for count in self.total_exceeded_counts()? {
            let ExceededCount {
                limit, value, most, ..
            } = count;
            let resource = if limit == "max_ops_total" {
                "operations"
            } else {
                "bytes of state"
            };
            violations.push(count.message(format!(
                "{label}: its classical functions hold {value} {resource}; it holds {most} in all ({limit})"
            )));
        }
        for count in self.traffic_exceeded_counts()? {
            let ExceededCount {
                limit, value, most, ..
            } = count;
            let detail = match limit {
                "max_calls_per_shot" => format!(
                    "{label}: one shot makes {value} calls to it; it takes {most} ({limit})"
                ),
                "max_bytes_per_shot" => format!(
                    "{label}: one shot's requests and answers to it take {value} bytes; it takes {most} ({limit})"
                ),
                _ => format!(
                    "{label}: {value} calls compute on it at once; it computes {most} ({limit})"
                ),
            };
            violations.push(count.message(detail));
        }
        Ok(())
    }
}

/// Resource usage of a classical function on one link instance.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/controller/FunctionUsage.md")]
pub struct FunctionUsage {
    /// Function name recorded in the call manifest.
    #[doc = include_str!("../python_links/controller/FunctionUsage/function.md")]
    pub function: String,
    /// Classical link ID used by the function.
    pub link: i64,
    /// Configured name of the function's link, when available.
    pub link_name: Option<String>,
    /// Controller instance for these calls, when recorded.
    pub controller: Option<usize>,
    /// Number of calls to this function on this link instance in one shot.
    #[doc = include_str!("../python_links/controller/FunctionUsage/calls_per_shot.md")]
    pub calls_per_shot: usize,
    /// Encoded request size in bytes recorded in the manifest.
    #[doc = include_str!("../python_links/controller/FunctionUsage/request_bytes.md")]
    pub request_bytes: usize,
    /// Encoded answer size in bytes recorded in the manifest.
    #[doc = include_str!("../python_links/controller/FunctionUsage/answer_bytes.md")]
    pub answer_bytes: usize,
    /// Maximum latency in nanoseconds from the manifest's latency budget.
    #[doc = include_str!("../python_links/controller/FunctionUsage/max_latency_ns.md")]
    pub max_latency_ns: Option<f64>,
    /// Compute cost when a processor was resolved and at least one path was observed.
    pub observed: Option<ObservedFunctionCost>,
    /// Resource costs evaluated from an explicitly provided static summary.
    pub static_cost: Option<StaticFunctionCost>,
}

impl fmt::Display for FunctionUsage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "FunctionUsage(function={}, link=",
            PythonString(&self.function)
        )?;
        match self.link_selector() {
            LinkSelector::Name(name) => write!(f, "{}", PythonString(name))?,
            LinkSelector::Id(id) => write!(f, "{id}")?,
        }
        let estimate = self.static_cost.as_ref();
        write!(
            f,
            ", op_count={}, unrolled={}, state_bytes={}, request_bytes={}, answer_bytes={}, \
             compute_cycles={}, compute_ns={}, max_latency_ns={}, calls_per_shot={}, cost={})",
            PythonOption(estimate.map(|cost| cost.op_count)),
            PythonOption(estimate.map(|cost| if cost.unrolled { "True" } else { "False" })),
            PythonOption(estimate.map(|cost| cost.state_bytes)),
            self.request_bytes,
            self.answer_bytes,
            PythonOption(estimate.map(|cost| cost.compute_cycles)),
            PythonOption(estimate.map(|cost| PythonFloat(cost.compute_ns))),
            PythonOption(self.max_latency_ns.map(PythonFloat)),
            self.calls_per_shot,
            PythonOption(estimate.map(|cost| &cost.cost)),
        )
    }
}

impl FunctionUsage {
    fn from_manifest(
        function: &ManifestFunction,
        controller: Option<usize>,
        calls_per_shot: usize,
    ) -> Self {
        Self {
            function: function.name.clone(),
            link: function.link,
            link_name: function.link_name.clone(),
            controller,
            calls_per_shot,
            request_bytes: function.request_bytes,
            answer_bytes: function.answer_bytes,
            max_latency_ns: function.latency_ns.map(|latency| latency.maximum),
            observed: None,
            static_cost: None,
        }
    }

    /// Link used by the function, identified by its configured name or numeric ID.
    #[doc = include_str!("../python_links/controller/FunctionUsage/link_selector.md")]
    pub fn link_selector(&self) -> LinkSelector<'_> {
        self.link_name
            .as_deref()
            .map_or(LinkSelector::Id(self.link), LinkSelector::Name)
    }

    /// Time that the evaluated static compute cost leaves within the latency budget.
    #[doc = include_str!("../python_links/controller/FunctionUsage/static_slack_ns.md")]
    pub fn static_slack_ns(&self) -> Option<f64> {
        Some(self.max_latency_ns? - self.static_cost.as_ref()?.compute_ns)
    }

    fn exceeded_latency(&self) -> Option<f64> {
        let most = self.max_latency_ns?;
        (self.static_cost.as_ref()?.compute_ns > most).then_some(most)
    }
}

/// A supplied function summary evaluated for its scheduled processor.
#[derive(Clone, Debug, PartialEq)]
pub struct StaticFunctionCost {
    /// Static resource summary supplied by the frontend.
    #[doc = include_str!("../python_links/controller/StaticFunctionCost/cost.md")]
    pub cost: FunctionCost,
    /// Operations stored on the processor, accounting for loop support.
    #[doc = include_str!("../python_links/controller/StaticFunctionCost/op_count.md")]
    pub op_count: u64,
    /// Whether the processor requires the function's loops to be unrolled.
    #[doc = include_str!("../python_links/controller/StaticFunctionCost/unrolled.md")]
    pub unrolled: bool,
    /// Bytes of argument and result payloads plus eight bytes per scalar local.
    #[doc = include_str!("../python_links/controller/StaticFunctionCost/state_bytes.md")]
    pub state_bytes: u128,
    /// Processor cycles on the statically supplied longest path.
    #[doc = include_str!("../python_links/controller/StaticFunctionCost/compute_cycles.md")]
    pub compute_cycles: u128,
    /// Duration of the static longest path at this processor's clock in nanoseconds.
    #[doc = include_str!("../python_links/controller/StaticFunctionCost/compute_ns.md")]
    pub compute_ns: f64,
}

/// The most expensive observed path using the assigned processor's cost table.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservedFunctionCost {
    /// Number of observed execution paths evaluated using the cost table.
    pub paths: usize,
    /// Operation counts for the highest-cost path.
    pub operations: OpCounts,
    /// Estimated processor cycles for the highest-cost path.
    pub compute_cycles: u128,
    /// Estimated duration of those processor cycles in nanoseconds.
    pub compute_ns: f64,
}

pub(super) const OVERFLOW: Error =
    Error::UnsupportedControllerReport("classical usage counts exceed the supported range");

fn invalid(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: "read classical controller usage",
        reason,
    }
}

fn peak_reservations(edges: BTreeMap<i64, i64>) -> i64 {
    let mut active = 0;
    let mut peak = 0;
    for delta in edges.into_values() {
        active += delta;
        peak = peak.max(active);
    }
    peak
}

fn configured_processors(control: &Value) -> impl Iterator<Item = (usize, usize, &Value, &Value)> {
    control["controllers"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .flat_map(|(index, controller)| {
            controller["limits"]["processors"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
                .map(move |(processor, row)| (index, processor, controller, row))
        })
}

fn processors_for<'a>(
    control: &'a Value,
    link: &ManifestFunction,
    instance: Option<usize>,
) -> Vec<(usize, usize, &'a Value, &'a Value)> {
    let matches: Vec<_> = configured_processors(control)
        .filter(|(index, _, _, _)| instance.is_none_or(|instance| instance == *index))
        .filter(|(_, _, _, row)| {
            row["links"].as_array().is_some_and(|ids| {
                ids.iter().any(|id| {
                    id.as_i64() == Some(link.link)
                        || id
                            .as_str()
                            .is_some_and(|name| link.link_name.as_deref() == Some(name))
                })
            })
        })
        .collect();
    if matches.len() <= 1 {
        return matches;
    }
    // A call with unresolved placement on a per-controller link counts against each instance.
    let unresolved = instance.is_none()
        && control["links"].as_array().is_some_and(|links| {
            links.iter().any(|row| {
                row["id"].as_i64() == Some(link.link)
                    && row["per_controller"].as_bool() == Some(true)
            })
        });
    if unresolved && matches.windows(2).all(|pair| pair[0].0 != pair[1].0) {
        matches
    } else {
        Vec::new()
    }
}

pub(super) fn operation_cycles(processor: &Value) -> OpCycles {
    let mut costs = OpCycles::default();
    for class in OpClass::ALL {
        if let Some(cycles) = processor["cycles_per_op"][class.name()].as_u64() {
            costs = costs.replace(class, cycles);
        }
    }
    costs
}

fn observed_cost(
    costs: &OpCycles,
    clock_ghz: f64,
    paths: &[OpCounts],
) -> Result<Option<ObservedFunctionCost>, Error> {
    let mut maximum: Option<(OpCounts, u128)> = None;
    for &operations in paths {
        let cycles = costs.cycles_for(&operations).ok_or(OVERFLOW)?;
        if maximum.is_none_or(|(_, previous)| cycles > previous) {
            maximum = Some((operations, cycles));
        }
    }
    Ok(
        maximum.map(|(operations, compute_cycles)| ObservedFunctionCost {
            paths: paths.len(),
            operations,
            compute_cycles,
            compute_ns: compute_cycles as f64 / clock_ghz,
        }),
    )
}

fn static_cost(
    profile: &FunctionCost,
    function: &ManifestFunction,
    costs: &OpCycles,
    clock_ghz: f64,
    loops: bool,
) -> Result<StaticFunctionCost, Error> {
    let payload = |bytes: usize| {
        bytes
            .checked_sub(HEADER_BYTES)
            .ok_or_else(|| invalid("message is smaller than its wire header"))
            .map(|size| size as u64)
    };
    let metrics = profile.evaluate(
        costs,
        loops,
        payload(function.request_bytes)?,
        payload(function.answer_bytes)?,
    )?;
    Ok(StaticFunctionCost {
        cost: profile.clone(),
        op_count: metrics.operations,
        unrolled: metrics.unrolled,
        state_bytes: metrics.state_bytes,
        compute_cycles: metrics.cycles,
        compute_ns: metrics.cycles as f64 / clock_ghz,
    })
}

#[derive(Deserialize)]
struct ClassicalMetadata {
    calls: Vec<ControllerCall>,
    manifest: CallManifest,
}

pub(crate) fn report_usage(
    program: &Scheduled,
    target: &Target,
    observations: &[OperationObservations<'_>],
    costs: &[FunctionCost],
) -> Result<ControllerUsage, Error> {
    let bytes = program.simulation_module().classical_metadata()?;
    let mut metadata: ClassicalMetadata =
        serde_json::from_slice(&bytes).map_err(|_| invalid("invalid classical metadata"))?;
    for function in &mut metadata.manifest.functions {
        if let Some(name) = program.link_names().get(&function.link) {
            function.link_name = Some(name.clone());
        }
    }
    let functions: BTreeMap<_, _> = metadata
        .manifest
        .functions
        .iter()
        .map(|function| (function.name.as_str(), function))
        .collect();
    let observations_by_name: BTreeMap<_, _> = observations
        .iter()
        .map(|row| (row.function, row.paths))
        .collect();
    if observations_by_name.len() != observations.len()
        || observations_by_name
            .keys()
            .any(|function| !functions.contains_key(function))
    {
        return Err(Error::UnsupportedControllerReport(
            "operation observations must uniquely identify a function in the program manifest",
        ));
    }
    let costs_by_name: BTreeMap<_, _> = costs
        .iter()
        .map(|cost| (cost.name.as_str(), cost))
        .collect();
    if costs_by_name.len() != costs.len()
        || costs_by_name
            .keys()
            .any(|name| !functions.contains_key(name))
    {
        return Err(Error::UnsupportedControllerReport(
            "static function costs must uniquely identify a function in the program manifest",
        ));
    }

    let mut links = BTreeMap::new();
    let mut spans_by_function = BTreeMap::<_, Vec<_>>::new();
    for call in &metadata.calls {
        let function = functions
            .get(call.function.as_str())
            .ok_or_else(|| invalid("missing call manifest function"))?;
        let start = call
            .submit_cycles
            .ok_or_else(|| invalid("missing submit cycle"))?;
        let duration = call
            .submit_duration_cycles
            .ok_or_else(|| invalid("missing submit duration"))?;
        let due = call
            .due_cycles
            .ok_or_else(|| invalid("missing answer due cycle"))?;
        let (row, edges) = links
            .entry((call.link, call.controller))
            .or_insert_with(|| {
                (
                    LinkUsage {
                        link: call.link,
                        name: function.link_name.clone(),
                        controller: call.controller,
                        calls_per_shot: 0,
                        busy_cycles: 0,
                        peak_slots_used: 0,
                        slots: function.slots,
                        largest_message_bytes: 0,
                        slot_bytes: function.slot_bytes,
                        bytes_per_shot: 0,
                        min_slack_cycles: None,
                    },
                    BTreeMap::new(),
                )
            });
        row.calls_per_shot += 1;
        row.busy_cycles = row.busy_cycles.checked_add(duration).ok_or(OVERFLOW)?;
        row.largest_message_bytes = row
            .largest_message_bytes
            .max(function.request_bytes.max(function.answer_bytes));
        row.bytes_per_shot = row
            .bytes_per_shot
            .checked_add(function.request_bytes)
            .and_then(|bytes| bytes.checked_add(function.answer_bytes))
            .ok_or(OVERFLOW)?;
        if let Some(first_use) = call.first_use_cycles {
            let slack = first_use.checked_sub(due).ok_or(OVERFLOW)?;
            row.min_slack_cycles = Some(row.min_slack_cycles.map_or(slack, |old| old.min(slack)));
        }
        let end = due.max(start.checked_add(1).ok_or(OVERFLOW)?);
        *edges.entry(start).or_insert(0) += 1;
        *edges.entry(end).or_insert(0) -= 1;
        spans_by_function
            .entry((call.function.as_str(), call.controller))
            .or_default()
            .push((start, end));
    }

    let control = target.export_control_system();
    let mut processors = BTreeMap::new();
    if configured_processors(control).any(|(_, _, _, settings)| {
        settings["links"]
            .as_array()
            .is_some_and(|links| !links.is_empty())
    }) {
        for (index, processor, controller, settings) in configured_processors(control) {
            let row = ProcessorUsage::from_config(
                index,
                processor,
                controller,
                settings,
                target.clock_ghz(),
            );
            processors.insert((index, processor), (row, BTreeMap::new()));
        }
    }

    let mut off_board = Vec::new();
    for ((name, instance), spans) in spans_by_function {
        let function = functions[name];
        let assignments = processors_for(control, function, instance);
        if assignments.is_empty() {
            off_board.push(FunctionUsage::from_manifest(
                function,
                instance,
                spans.len(),
            ));
        }
        for (index, processor, _, settings) in assignments {
            let (row, edges) = processors
                .get_mut(&(index, processor))
                .ok_or_else(|| invalid("assigned processor is absent from the control system"))?;
            if let Some(usage) = row
                .functions
                .last_mut()
                .filter(|usage| usage.function == name)
            {
                // Instance groups are consecutive for each function in spans_by_function.
                usage.calls_per_shot = usage
                    .calls_per_shot
                    .checked_add(spans.len())
                    .ok_or(OVERFLOW)?;
                if usage.controller != instance {
                    usage.controller = None;
                }
            } else {
                let mut usage = FunctionUsage::from_manifest(function, instance, spans.len());
                let observations = observations_by_name.get(name);
                let profile = costs_by_name.get(name);
                if observations.is_some() || profile.is_some() {
                    let costs = operation_cycles(settings);
                    if let Some(paths) = observations {
                        usage.observed = observed_cost(&costs, row.clock_ghz, paths)?;
                    }
                    if let Some(profile) = profile {
                        usage.static_cost = Some(static_cost(
                            profile,
                            function,
                            &costs,
                            row.clock_ghz,
                            row.supports_loops(),
                        )?);
                    }
                }
                row.functions.push(usage);
            }
            for &(start, end) in &spans {
                *edges.entry(start).or_insert(0) += 1;
                *edges.entry(end).or_insert(0) -= 1;
            }
        }
    }

    // An assigned function occupies storage even on a processor that never calls it in this shot.
    for (&name, function) in &functions {
        for (index, processor, _, settings) in processors_for(control, function, None) {
            let (row, _) = processors
                .get_mut(&(index, processor))
                .ok_or_else(|| invalid("assigned processor is absent from the control system"))?;
            if row.functions.iter().any(|usage| usage.function == name) {
                continue;
            }
            let mut usage = FunctionUsage::from_manifest(function, None, 0);
            if let Some(profile) = costs_by_name.get(name) {
                usage.static_cost = Some(static_cost(
                    profile,
                    function,
                    &operation_cycles(settings),
                    row.clock_ghz,
                    row.supports_loops(),
                )?);
            }
            row.functions.push(usage);
        }
    }
    Ok(ControllerUsage {
        links: links
            .into_values()
            .map(|(mut row, edges)| {
                row.peak_slots_used = peak_reservations(edges);
                row
            })
            .collect(),
        processors: processors
            .into_values()
            .map(|(mut row, edges)| {
                row.functions
                    .sort_by(|left, right| left.function.cmp(&right.function));
                row.peak_concurrent_calls = peak_reservations(edges);
                row
            })
            .collect(),
        off_board,
    })
}
