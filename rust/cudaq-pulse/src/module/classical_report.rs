// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::mem;

use cudaq_pulse_sys as sys;

use super::{Buffer, Module, check_status};
use crate::{
    Error,
    export::{ClassicalReportEntry, ControllerCall},
};

const REPORT: &str = "read scheduled classical report";

fn invalid(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: REPORT,
        reason,
    }
}

impl Module {
    /// Read scheduled instances of classical calls using depletion times in ns.
    pub(crate) fn classical_report(
        &self,
        depletion: &[f64],
    ) -> Result<Vec<ClassicalReportEntry>, Error> {
        // SAFETY: The native output record contains integers and pointers.
        let mut raw: sys::cqp_classical_report = unsafe { mem::zeroed() };
        raw.size = mem::size_of::<sys::cqp_classical_report>();
        let depletion = sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: depletion.as_ptr(),
            count: depletion.len(),
        };
        // SAFETY: The module and depletion slice are live, and raw is writable.
        let status =
            unsafe { sys::cqp_module_classical_report(self.raw.as_ptr(), depletion, &mut raw) };
        let storage = Buffer(raw.storage);
        check_status(status)?;
        // SAFETY: A successful call returns typed views owned by storage.
        let (strings, calls, iterations) = unsafe {
            (
                storage.table_strings(raw.strings, REPORT)?,
                storage.column(raw.calls, raw.count, REPORT)?,
                storage.column(raw.iterations.data, raw.iterations.count, REPORT)?,
            )
        };
        calls
            .iter()
            .map(|row| {
                let present = |flag, value| (u32::from(row.present) & flag != 0).then_some(value);
                let end = row
                    .iteration
                    .begin
                    .checked_add(row.iteration.count)
                    .ok_or_else(|| invalid("iteration range overflow"))?;
                let iteration = iterations
                    .get(row.iteration.begin..end)
                    .ok_or_else(|| invalid("iteration outside the table"))?
                    .iter()
                    .copied()
                    .map(Some)
                    .collect();
                let link_name = (row.link_name != usize::MAX)
                    .then(|| strings.get(row.link_name).map(str::to_owned))
                    .transpose()?;
                let controller = present(sys::CQP_CLASSICAL_REPORT_CONTROLLER, row.controller)
                    .map(usize::try_from)
                    .transpose()
                    .map_err(|_| invalid("invalid controller index"))?;
                Ok(ClassicalReportEntry {
                    call: ControllerCall {
                        function: strings.get(row.function)?.to_owned(),
                        link: row.link,
                        link_name,
                        controller,
                        segment: usize::try_from(row.segment)
                            .map_err(|_| invalid("invalid segment index"))?,
                        submit_cycles: Some(row.submit),
                        submit_duration_cycles: Some(row.submit_duration),
                        due_cycles: Some(row.due),
                        taken_cycles: present(sys::CQP_CLASSICAL_REPORT_TAKEN, row.taken),
                        first_use_cycles: present(
                            sys::CQP_CLASSICAL_REPORT_FIRST_USE,
                            row.first_use,
                        ),
                        deadline_cycles: present(sys::CQP_CLASSICAL_REPORT_DEADLINE, row.deadline),
                        exposed_cycles: present(sys::CQP_CLASSICAL_REPORT_EXPOSED, row.exposed),
                        iteration,
                    },
                    dispatch_key: row.dispatch_key,
                })
            })
            .collect()
    }
}
