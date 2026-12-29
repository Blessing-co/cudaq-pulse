// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, mem, ptr};

use cudaq_pulse_sys as sys;

use super::{Buffer, Module, check_status};
use crate::Error;

impl Module {
    pub(crate) fn program_window(
        &self,
        start: i64,
        end: i64,
        phases: &BTreeMap<i64, f64>,
        restart_ns: Option<f64>,
    ) -> Result<Self, Error> {
        let phases = phases
            .iter()
            .map(|(&tone, &phase_rad)| sys::cqp_window_phase {
                size: mem::size_of::<sys::cqp_window_phase>(),
                tone,
                phase_rad,
            })
            .collect::<Vec<_>>();
        let mut result = ptr::null_mut();
        // SAFETY: The input slice is alive for the call and the output slot is writable.
        let status = unsafe {
            sys::cqp_module_program_window(
                self.raw.as_ptr(),
                start,
                end,
                phases.as_ptr(),
                phases.len(),
                restart_ns.unwrap_or(f64::NAN),
                &mut result,
            )
        };
        check_status(status)?;
        Self::from_raw(result, "cut program window")
    }

    pub(crate) fn window_tones(&self, start: i64) -> Result<BTreeMap<i64, (f64, i64)>, Error> {
        // SAFETY: The zero values are valid and size is initialized before calling the ABI.
        let mut raw: sys::cqp_window_tone_table = unsafe { mem::zeroed() };
        raw.size = mem::size_of_val(&raw);
        // SAFETY: The module is live and raw is writable.
        let status = unsafe { sys::cqp_module_window_tones(self.raw.as_ptr(), start, &mut raw) };
        let storage = Buffer(raw.storage);
        check_status(status)?;
        // SAFETY: A successful native call returns this column in storage.
        let tones = unsafe { storage.column(raw.tones, raw.count, "read program window tones") }?;
        Ok(tones
            .iter()
            .map(|row| (row.tone, (row.detuning_hz, row.last_set_phase_cycles)))
            .collect())
    }
}
