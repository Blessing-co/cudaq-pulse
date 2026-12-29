// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{fmt, time::Duration};

use crate::{CompileMetrics, CompiledKernel, Scheduled};

/// Elapsed time of the stages executed during Rust kernel compilation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CompileTimings {
    pub(super) trace: Duration,
    pub(super) ffi: Duration,
    pub(super) passes: Duration,
    pub(super) schedule: Duration,
}

impl CompileTimings {
    /// Milliseconds spent recording the Rust kernel's packed operations.
    #[doc = include_str!("../python_links/compiler/CompileTimings/trace_ms.md")]
    pub fn trace_ms(&self) -> f64 {
        self.trace.as_secs_f64() * 1_000.0
    }

    /// Milliseconds spent building the native module and configuring its target.
    #[doc = include_str!("../python_links/compiler/CompileTimings/ffi_ms.md")]
    pub fn ffi_ms(&self) -> f64 {
        self.ffi.as_secs_f64() * 1_000.0
    }

    /// Milliseconds spent preparing the compiler passes and running the passes
    /// that can execute before binding arguments.
    #[doc = include_str!("../python_links/compiler/CompileTimings/passes_ms.md")]
    pub fn passes_ms(&self) -> f64 {
        self.passes.as_secs_f64() * 1_000.0
    }

    /// Milliseconds spent scheduling and checking the module during compilation.
    /// This is zero when argument binding defers scheduling to lowering.
    #[doc = include_str!("../python_links/compiler/CompileTimings/schedule_ms.md")]
    pub fn schedule_ms(&self) -> f64 {
        self.schedule.as_secs_f64() * 1_000.0
    }

    /// Sum of the four measured stages in milliseconds.
    #[doc = include_str!("../python_links/compiler/CompileTimings/total_ms.md")]
    pub fn total_ms(&self) -> f64 {
        (self.trace + self.ffi + self.passes + self.schedule).as_secs_f64() * 1_000.0
    }
}

/// Size, target, and stage timings for one Rust compilation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompileReport<'a> {
    /// Operation and parameter counts.
    pub counts: CompileMetrics,
    /// Elapsed time of the compilation stages.
    pub timings: &'a CompileTimings,
    /// Quantum system name, or an empty string for an unnamed target document.
    #[doc = include_str!("../python_links/compiler/CompileReport/quantum_system.md")]
    pub quantum_system: &'a str,
}

impl fmt::Display for CompileReport<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let plural = if self.counts.op_count == 1 {
            "op"
        } else {
            "ops"
        };
        write!(f, "<CompileMetrics {} {plural}", self.counts.op_count)?;
        if !self.quantum_system.is_empty() {
            write!(f, " on {}", self.quantum_system)?;
        }
        write!(
            f,
            ", {:.2} ms: trace {:.2}, ffi {:.2}, passes {:.2}, schedule {:.2}>",
            self.timings.total_ms(),
            self.timings.trace_ms(),
            self.timings.ffi_ms(),
            self.timings.passes_ms(),
            self.timings.schedule_ms()
        )
    }
}

impl CompiledKernel {
    /// Read the timing recorded during compilation. Lowering a call preserves
    /// these measurements.
    pub fn compile_timings(&self) -> &CompileTimings {
        &self.call_target.properties.timings
    }

    /// Name of the quantum system that produced the compile target. A raw target
    /// document without a system object has an empty name.
    pub fn quantum_system_name(&self) -> &str {
        self.call_target.target.system_name()
    }

    /// The compile counts, target name and timing measurements together.
    #[doc = include_str!("../python_links/compiler/CompiledKernel/compile_report.md")]
    pub fn compile_report(&self) -> CompileReport<'_> {
        CompileReport {
            counts: self.metrics(),
            timings: self.compile_timings(),
            quantum_system: self.quantum_system_name(),
        }
    }
}

impl Scheduled {
    /// Timing of the Rust compilation this schedule came from. An MLIR program
    /// read by the loader has zero times for these Rust compilation stages.
    pub fn compile_timings(&self) -> &CompileTimings {
        &self.target.properties.timings
    }

    /// Name of the quantum system used to compile or load this program.
    pub fn quantum_system_name(&self) -> &str {
        self.target().system_name()
    }

    /// The original compilation report of this call.
    pub fn compile_report(&self) -> CompileReport<'_> {
        CompileReport {
            counts: self.metrics(),
            timings: self.compile_timings(),
            quantum_system: self.quantum_system_name(),
        }
    }
}
