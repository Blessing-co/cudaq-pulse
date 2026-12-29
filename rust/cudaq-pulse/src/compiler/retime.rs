// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{CompileError, CompileOptions, CompiledKernel, Kernel, Scheduled, Target, compile};

impl<'a> Kernel<'a> {
    /// Schedule this recorded kernel on a target whose only changes are drive
    /// and readout line delays. The Rust kernel body is reused from its trace.
    /// Returns `None` when the delays are equivalent, when another target
    /// setting has changed, or when the kernel needs runtime carrier placement
    /// or calls separately scheduled definitions.
    pub fn reschedule_for_line_delays(
        &self,
        target: &'a Target,
        options: &CompileOptions<'_>,
    ) -> Result<Option<CompiledKernel>, CompileError> {
        if self.slot_count > 0
            || self.has_definition_calls
            || !self.target.has_only_new_line_delays(target)
        {
            return Ok(None);
        }
        let mut trace = self.clone();
        trace.target = target;
        trace.reused_trace_for_line_delays = true;
        trace.trace_duration = std::time::Duration::ZERO;
        compile(&trace, options).map(Some)
    }
}

impl Scheduled {
    /// Whether this call came from a recorded kernel compiled again for new
    /// line delays. Values supplied at lowering may independently move timings.
    #[doc = include_str!("../python_links/compiler/Scheduled/rescheduled_for_line_delays.md")]
    pub fn rescheduled_for_line_delays(&self) -> bool {
        self.target.properties.reused_trace_for_line_delays
    }
}
