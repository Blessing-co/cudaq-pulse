// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use serde_json::Value;

use super::{FunctionCost, OpClass, OpCycles, ProcessorStaticLimits, ProcessorTrafficLimits, file};
use crate::{
    ClassicalFunction, Error,
    formatting::{PythonFloat, PythonString, PythonTuple, write_python_tuple},
    wire::{HEADER_BYTES, Part, Schema},
};

/// A link assigned to a classical processor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProcessorLink<'a> {
    /// A link selected by its name in the control system.
    Name(&'a str),
    /// A link selected by its numeric ID.
    Id(u64),
}

impl fmt::Display for ProcessorLink<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Name(name) => write!(f, "{}", PythonString(name)),
            Self::Id(id) => write!(f, "{id}"),
        }
    }
}

/// A malformed processor configuration.
#[derive(Debug, Eq, PartialEq)]
pub struct ProcessorError(file::InvalidField);

impl fmt::Display for ProcessorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (field, reason) = &self.0;
        write!(f, "{field}: {reason}")
    }
}

impl std::error::Error for ProcessorError {}

/// A classical processor and its link, execution, and resource configuration.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/controller/Processor.md")]
pub struct Processor {
    record: Value,
}

/// Resources used by one classical function on a processor outside a schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct StandaloneFunctionUsage {
    /// Name of the resolved function.
    pub function: String,
    /// Numeric link ID in the declaration.
    pub link: u32,
    /// Operations stored on the processor, accounting for loop support.
    pub op_count: u64,
    /// Whether the processor requires the function's loops to be unrolled.
    pub unrolled: bool,
    /// State bytes for arguments, results, and local variables.
    pub state_bytes: u128,
    /// Request size, including the wire header.
    pub request_bytes: u64,
    /// Answer size, including the wire header.
    pub answer_bytes: u64,
    /// Processor cycles on the longest path.
    pub compute_cycles: u128,
    /// Compute time in nanoseconds when the processor has a clock override.
    pub compute_ns: Option<f64>,
    /// Maximum service latency in nanoseconds.
    pub max_latency_ns: f64,
    /// Static resource summary supplied by the frontend.
    pub cost: FunctionCost,
}

impl StandaloneFunctionUsage {
    /// The calls per shot are unknown for an unscheduled function.
    pub fn calls_per_shot(&self) -> Option<usize> {
        None
    }

    /// Compute time remaining within the latency budget, when the clock is known.
    pub fn slack_ns(&self) -> Option<f64> {
        Some(self.max_latency_ns - self.compute_ns?)
    }
}

impl Processor {
    /// Read a processor from the same dictionary accepted in a quantum-system file.
    ///
    /// The system checks that a named link exists and is assigned to at most one processor.
    pub fn from_dict(input: &Value) -> Result<Self, ProcessorError> {
        let record = file::processor_record(input, "processor").map_err(ProcessorError)?;
        Ok(Self { record })
    }

    /// Write the complete processor configuration, including defaulted fields.
    #[doc = include_str!("../python_links/controller/Processor/as_dict.md")]
    pub fn as_dict(&self) -> Value {
        self.record.clone()
    }

    /// Configured links in declaration order.
    #[doc = include_str!("../python_links/controller/Processor/links.md")]
    pub fn links(&self) -> Vec<ProcessorLink<'_>> {
        self.record["links"]
            .as_array()
            .expect("validated processor links")
            .iter()
            .map(|link| {
                link.as_str().map_or_else(
                    || ProcessorLink::Id(link.as_u64().expect("validated link ID")),
                    ProcessorLink::Name,
                )
            })
            .collect()
    }

    /// Configured clock override, in gigahertz.
    #[doc = include_str!("../python_links/controller/Processor/clock_ghz.md")]
    pub fn clock_ghz(&self) -> Option<f64> {
        self.record["clock_ghz"].as_f64()
    }

    /// Processor cycles per operation.
    #[doc = include_str!("../python_links/controller/Processor/cycles_per_op.md")]
    pub fn cycles_per_op(&self) -> OpCycles {
        super::usage::operation_cycles(&self.record)
    }

    /// Operation classes the processor cannot execute.
    #[doc = include_str!("../python_links/controller/Processor/unsupported.md")]
    pub fn unsupported(&self) -> impl ExactSizeIterator<Item = OpClass> + '_ {
        self.record["unsupported"]
            .as_array()
            .expect("validated unsupported operations")
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .and_then(OpClass::from_name)
                    .expect("validated operation class")
            })
    }

    /// Whether the processor executes counted loops without unrolling them.
    #[doc = include_str!("../python_links/controller/Processor/loops.md")]
    pub fn loops(&self) -> bool {
        !self.unsupported().any(|op| op == OpClass::Loop)
    }

    /// Evaluate a resolved classical declaration and its static cost on this processor.
    ///
    /// Supply a cost with the same name as the declaration. The declaration gives
    /// the fixed wire signature and numeric link ID. The result uses this
    /// processor's operation timings and loop support, with compute time available
    /// when the processor itself defines a clock.
    #[doc = include_str!("../python_links/controller/Processor/usage.md")]
    pub fn usage(
        &self,
        function: &ClassicalFunction,
        cost: FunctionCost,
    ) -> Result<StandaloneFunctionUsage, Error> {
        if cost.name != function.name {
            return Err(Error::UnsupportedControllerReport(
                "the static cost name must match the classical function name",
            ));
        }
        let schema = Schema::for_function(function)?;
        let payload_bytes = |part| {
            schema
                .fields(part)
                .iter()
                .map(|field| u64::from(field.size_bytes))
                .sum::<u64>()
        };
        let arguments = payload_bytes(Part::Arguments);
        let results = payload_bytes(Part::Results);
        let metrics = cost.evaluate(&self.cycles_per_op(), self.loops(), arguments, results)?;
        Ok(StandaloneFunctionUsage {
            function: function.name.clone(),
            link: function.link,
            op_count: metrics.operations,
            unrolled: metrics.unrolled,
            state_bytes: metrics.state_bytes,
            request_bytes: HEADER_BYTES as u64 + arguments,
            answer_bytes: HEADER_BYTES as u64 + results,
            compute_cycles: metrics.cycles,
            compute_ns: self.clock_ghz().map(|clock| metrics.cycles as f64 / clock),
            max_latency_ns: function.maximum_ns,
            cost,
        })
    }

    /// Whether the processor requires statically bounded functions.
    #[doc = include_str!("../python_links/controller/Processor/fixed_cost_only.md")]
    pub fn fixed_cost_only(&self) -> bool {
        self.record["fixed_cost_only"]
            .as_bool()
            .expect("validated processor mode")
    }

    /// Fixed function dispatch keys in the order the configuration gives them.
    #[doc = include_str!("../python_links/controller/Processor/dispatch_keys.md")]
    pub fn dispatch_keys(&self) -> impl ExactSizeIterator<Item = (&str, u32)> + '_ {
        self.record["dispatch_keys"]
            .as_object()
            .expect("validated dispatch key mapping")
            .iter()
            .map(|(name, key)| {
                let key = key
                    .as_u64()
                    .and_then(|key| u32::try_from(key).ok())
                    .expect("validated dispatch key");
                (name.as_str(), key)
            })
    }

    /// Stored-code and state-memory limits.
    pub fn static_limits(&self) -> ProcessorStaticLimits {
        ProcessorStaticLimits {
            max_ops_per_function: self.record["max_ops_per_function"].as_u64(),
            max_ops_total: self.record["max_ops_total"].as_u64(),
            max_state_bytes_per_function: self.record["max_state_bytes_per_function"].as_u64(),
            max_state_bytes_total: self.record["max_state_bytes_total"].as_u64(),
        }
    }

    /// Limits on calls and message traffic.
    pub fn traffic_limits(&self) -> ProcessorTrafficLimits {
        ProcessorTrafficLimits {
            max_calls_per_shot: self.record["max_calls_per_shot"].as_u64(),
            max_bytes_per_shot: self.record["max_bytes_per_shot"].as_u64(),
            max_concurrent_calls: self.record["max_concurrent_calls"]
                .as_u64()
                .expect("validated call limit"),
        }
    }
}

struct Unavailable(OpClass);

impl fmt::Display for Unavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.0.name();
        write!(f, "<OpClass.{}: '{name}'>", name.to_ascii_uppercase())
    }
}

impl fmt::Display for Processor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Processor(links={}", PythonTuple(&self.links()))?;
        if let Some(clock) = self.record["clock_ghz"].as_number() {
            if let Some(integer) = clock.as_u64() {
                write!(f, ", clock_ghz={integer}")?;
            } else {
                write!(f, ", clock_ghz={}", PythonFloat(clock.as_f64().unwrap()))?;
            }
        }
        let costs = self.cycles_per_op();
        if costs != OpCycles::default() {
            write!(f, ", cycles_per_op={costs}")?;
        }
        let unsupported = self.unsupported();
        if unsupported.len() > 0 {
            f.write_str(", unsupported=")?;
            write_python_tuple(f, unsupported.map(Unavailable))?;
        }
        for name in [
            "max_concurrent_calls",
            "max_ops_per_function",
            "max_ops_total",
            "max_state_bytes_per_function",
            "max_state_bytes_total",
            "max_calls_per_shot",
            "max_bytes_per_shot",
        ] {
            if let Some(value) = self.record[name].as_u64()
                && (name != "max_concurrent_calls" || value != 1)
            {
                write!(f, ", {name}={value}")?;
            }
        }
        if self.fixed_cost_only() {
            f.write_str(", fixed_cost_only=True")?;
        }
        let keys = self.dispatch_keys();
        if keys.len() > 0 {
            f.write_str(", dispatch_keys={")?;
            for (i, (name, key)) in keys.enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{}: {key}", PythonString(name))?;
            }
            f.write_str("}")?;
        }
        f.write_str(")")
    }
}
