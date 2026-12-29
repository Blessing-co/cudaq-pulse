// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::mem;

use cudaq_pulse_sys as sys;

use super::{Buffer, Module, check_status};
use crate::{Error, export::LineRole};

const OPERATION: &str = "read allocated program lines";

pub(crate) struct AllocatedLine {
    pub(crate) role: LineRole,
    pub(crate) place: usize,
    pub(crate) qudits: Vec<i64>,
}

impl Module {
    pub(crate) fn allocated_lines(&self) -> Result<Vec<AllocatedLine>, Error> {
        // SAFETY: This C record contains integer and nullable pointer fields.
        let mut raw: sys::cqp_program_line_table = unsafe { mem::zeroed() };
        raw.size = mem::size_of_val(&raw);
        // SAFETY: The module is live and raw identifies writable storage.
        let status = unsafe { sys::cqp_module_lines(self.raw.as_ptr(), &mut raw) };
        let storage = Buffer(raw.storage);
        check_status(status)?;
        // SAFETY: The C API owns both columns in `storage` on success.
        // Column and range bounds are checked before reading either view.
        let (lines, qudits) = unsafe {
            (
                storage.column(raw.lines, raw.line_count, OPERATION)?,
                storage.column(raw.qudits.data, raw.qudits.count, OPERATION)?,
            )
        };
        lines
            .iter()
            .map(|line| {
                let role = match line.role {
                    0 => LineRole::Drive,
                    1 => LineRole::Readout,
                    2 => LineRole::Coupling,
                    _ => return Err(invalid("unknown line role")),
                };
                let place = usize::try_from(line.place).map_err(|_| invalid("negative ordinal"))?;
                let end = line
                    .qudits
                    .begin
                    .checked_add(line.qudits.count)
                    .ok_or_else(|| invalid("carrier range overflows"))?;
                let carriers = qudits
                    .get(line.qudits.begin..end)
                    .filter(|carriers| !carriers.is_empty())
                    .ok_or_else(|| invalid("line has no valid carriers"))?;
                let mut qudits = carriers.to_vec();
                qudits.sort_unstable();
                Ok(AllocatedLine {
                    role,
                    place,
                    qudits,
                })
            })
            .collect()
    }
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: OPERATION,
        reason,
    }
}
