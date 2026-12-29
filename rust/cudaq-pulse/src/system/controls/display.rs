// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt::{self, Display};

use serde_json::Value;

use super::{ControlSystem, ControllerConfiguration};
use crate::{
    controller::Shot,
    formatting::{PythonArguments, PythonFloat, PythonString, PythonTuple},
};

impl Display for ControlSystem<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ControlSystem(")?;
        let mut args = PythonArguments::default();
        let controllers: Vec<_> = self.controllers().collect();
        if !controllers.is_empty() {
            args.write(f, "controllers", PythonTuple(&controllers))?;
        }
        if !self.link_order.is_empty() {
            args.write_with(f, "links", |f| {
                f.write_str("{")?;
                for (index, result) in self.links().enumerate() {
                    let (name, link) = result.map_err(|_| fmt::Error)?;
                    if index != 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{}: {link}", PythonString(name))?;
                }
                f.write_str("}")
            })?;
        }
        if let Some(limit) = self.max_concurrent_drives() {
            args.write(f, "max_concurrent_drives", limit)?;
        }
        if let Some(limit) = self.max_concurrent_readouts() {
            args.write(f, "max_concurrent_readouts", limit)?;
        }
        let penalty = self.line_switch_penalty_cycles();
        if penalty != 0 {
            args.write(f, "line_switch_penalty_cycles", penalty)?;
        }
        if !self.record["reference_clock_ghz"].is_null() {
            args.write(
                f,
                "reference_clock_ghz",
                Literal(&self.record["reference_clock_ghz"]),
            )?;
        }
        f.write_str(")")
    }
}

impl Display for ControllerConfiguration<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The file and the controller declaration can order their fields differently.
        const FIELDS: &[&str] = &[
            "clock_ghz",
            "cycles_per_timestep",
            "instruction_cycles",
            "min_idle_cycles",
            "min_pulse_cycles",
            "max_pulse_cycles",
            "sample_rate_ghz",
            "waveform_memory_samples",
            "max_frequencies_per_line",
            "max_amplitude",
            "detectors",
            "detector_recovery_cycles",
            "feedback_latency_cycles",
            "acquisition_stop_dead_cycles",
            "max_pulses",
            "max_fine_delay_ns",
            "alignment_tolerance_cycles",
            "supports_timeouts",
            "max_instructions",
            "max_program_duration",
            "waveform_memory",
            "persistent_frames",
            "blocks_on_calls",
            "drive_lines",
            "readout_lines",
            "update_buses",
            "space_updates",
            "peer_latency_cycles",
            "clock_skew_cycles",
            "supports",
            "backend",
            "model",
            "version",
            "processors",
            "max_slew_per_ns",
            "max_frequency_offset_hz",
            "move_lines",
            "shot",
            "max_line_instructions",
            "max_condition_readouts",
            "fine_delay_step_ns",
        ];

        f.write_str("Controller(")?;
        let mut args = PythonArguments::default();
        for &name in FIELDS {
            if name == "move_lines" {
                if !self.move_lines().is_empty() {
                    args.write(f, name, PythonTuple(self.move_lines()))?;
                }
                continue;
            }
            let value = &self.record[name];
            if is_default(name, value) {
                continue;
            }
            match name {
                "drive_lines" => write_tuple(f, &mut args, name, self.drive_lines())?,
                "readout_lines" => write_tuple(f, &mut args, name, self.readout_lines())?,
                "update_buses" => write_tuple(f, &mut args, name, self.update_buses())?,
                "processors" => write_tuple(f, &mut args, name, self.processors())?,
                "supports" => {
                    let supports: Vec<_> = self
                        .supports()
                        .unwrap_or_default()
                        .into_iter()
                        .map(|capability| EnumValue("Capability", capability.as_str()))
                        .collect();
                    args.write(f, name, PythonTuple(&supports))?;
                }
                "waveform_memory" => {
                    let scope = value.as_str().ok_or(fmt::Error)?;
                    args.write(f, name, EnumValue("WaveformMemoryScope", scope))?;
                }
                "detectors" | "peer_latency_cycles" if value.is_object() => {
                    args.write_with(f, name, |f| write_mapping(f, value, true))?;
                }
                "shot" => {
                    let shot = Shot::from_dict(value).map_err(|_| fmt::Error)?;
                    if shot != Shot::default() {
                        args.write(f, name, shot)?;
                    }
                }
                _ => args.write(f, name, Literal(value))?,
            }
        }
        f.write_str(")")?;
        let coupling = self
            .coupling_lines()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| fmt::Error)?;
        if !coupling.is_empty() {
            f.write_str(".with_coupling_lines([")?;
            write_items(f, coupling.iter())?;
            f.write_str("])")?;
        }
        Ok(())
    }
}

fn is_default(name: &str, value: &Value) -> bool {
    value.is_null()
        || match name {
            "cycles_per_timestep" | "instruction_cycles" => value.as_u64() == Some(1),
            "min_idle_cycles"
            | "min_pulse_cycles"
            | "detector_recovery_cycles"
            | "feedback_latency_cycles"
            | "acquisition_stop_dead_cycles"
            | "max_fine_delay_ns"
            | "alignment_tolerance_cycles"
            | "clock_skew_cycles"
            | "fine_delay_step_ns" => value.as_f64() == Some(0.0),
            "supports_timeouts" => value.as_bool() == Some(true),
            "persistent_frames" | "blocks_on_calls" | "space_updates" => {
                value.as_bool() == Some(false)
            }
            "waveform_memory" => value.as_str() == Some("per_line"),
            "drive_lines" | "readout_lines" | "update_buses" | "processors" => {
                value.as_array().is_some_and(Vec::is_empty)
            }
            "detectors" | "max_line_instructions" | "peer_latency_cycles" => {
                value.as_object().is_some_and(serde_json::Map::is_empty)
            }
            _ => false,
        }
}

fn write_tuple<T: Display, E>(
    f: &mut fmt::Formatter<'_>,
    args: &mut PythonArguments,
    name: &str,
    values: impl Iterator<Item = Result<T, E>>,
) -> fmt::Result {
    let values = values
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| fmt::Error)?;
    args.write(f, name, PythonTuple(&values))
}

struct EnumValue<'a>(&'a str, &'a str);

impl Display for EnumValue<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<{}.{}: {}>",
            self.0,
            self.1.to_ascii_uppercase(),
            PythonString(self.1)
        )
    }
}

struct Literal<'a>(&'a Value);

impl Display for Literal<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Value::Null => f.write_str("None"),
            Value::Bool(true) => f.write_str("True"),
            Value::Bool(false) => f.write_str("False"),
            Value::Number(number) if number.is_f64() => {
                PythonFloat(number.as_f64().ok_or(fmt::Error)?).fmt(f)
            }
            Value::Number(number) => number.fmt(f),
            Value::String(value) => PythonString(value).fmt(f),
            Value::Array(values) => {
                f.write_str("[")?;
                write_items(f, values.iter().map(Literal))?;
                f.write_str("]")
            }
            Value::Object(_) => write_mapping(f, self.0, false),
        }
    }
}

fn write_mapping(f: &mut fmt::Formatter<'_>, value: &Value, numeric_keys: bool) -> fmt::Result {
    let fields = value.as_object().ok_or(fmt::Error)?;
    f.write_str("{")?;
    for (index, (key, item)) in fields.iter().enumerate() {
        if index != 0 {
            f.write_str(", ")?;
        }
        if numeric_keys {
            write!(f, "{}", key.parse::<i64>().map_err(|_| fmt::Error)?)?;
        } else {
            write!(f, "{}", PythonString(key))?;
        }
        write!(f, ": {}", Literal(item))?;
    }
    f.write_str("}")
}

fn write_items(
    f: &mut fmt::Formatter<'_>,
    values: impl Iterator<Item = impl Display>,
) -> fmt::Result {
    for (index, value) in values.enumerate() {
        if index != 0 {
            f.write_str(", ")?;
        }
        value.fmt(f)?;
    }
    Ok(())
}
