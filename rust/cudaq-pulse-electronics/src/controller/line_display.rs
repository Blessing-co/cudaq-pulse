// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use serde_json::Value;

use super::{DriveLine, LineOptions, ReadoutLine, ReadoutSource};
use crate::formatting::{PythonFloat, PythonString, PythonTuple};

impl fmt::Display for DriveLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let options = self.options();
        write_start(f, "DriveLine", self.qudits(), &options.line)?;
        if options.broadcast {
            f.write_str(", broadcast=True")?;
            write_value(f, "frequency_hz", options.frequency_hz.map(PythonFloat))?;
        }
        write_name_and_transition(f, &options.line)?;
        write_value(
            f,
            "amplitude_scale_rad_per_ns",
            options.amplitude_scale_rad_per_ns.map(PythonFloat),
        )?;
        if !options.calibrations.is_empty() {
            f.write_str(", calibrations={")?;
            for (index, record) in options.calibrations.iter().enumerate() {
                if index != 0 {
                    f.write_str(", ")?;
                }
                write_calibration(f, record)?;
            }
            f.write_str("}")?;
        }
        write_value(
            f,
            "max_slew_per_ns",
            options.max_slew_per_ns.map(PythonFloat),
        )?;
        write_value(
            f,
            "max_frequency_offset_hz",
            options.max_frequency_offset_hz.map(PythonFloat),
        )?;
        if options.reaches_moving {
            f.write_str(", reaches_moving=True")?;
        }
        write_value(f, "max_instructions", options.line.max_instructions)?;
        if let Some(sources) = &options.feedback_from {
            f.write_str(", feedback_from=[")?;
            for (index, source) in sources.iter().enumerate() {
                if index != 0 {
                    f.write_str(", ")?;
                }
                match source {
                    ReadoutSource::Name(name) => write!(f, "{}", PythonString(name))?,
                    ReadoutSource::Qudit(qudit) => write!(f, "{qudit}")?,
                }
            }
            f.write_str("]")?;
        }
        f.write_str(")")
    }
}

impl fmt::Display for ReadoutLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let options = self.options();
        write_start(f, "ReadoutLine", self.qudits(), options)?;
        write_name_and_transition(f, options)?;
        write_value(f, "max_instructions", options.max_instructions)?;
        let delays = self.return_delay_ns();
        let first = delays[&self.qudits()[0]];
        if delays.values().all(|&delay| delay == first) {
            if first != 0.0 {
                write!(f, ", return_delay_ns={}", PythonFloat(first))?;
            }
        } else {
            f.write_str(", return_delay_ns={")?;
            for (index, carrier) in self.qudits().iter().enumerate() {
                if index != 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{carrier}: {}", PythonFloat(delays[carrier]))?;
            }
            f.write_str("}")?;
        }
        f.write_str(")")
    }
}

fn write_start(
    f: &mut fmt::Formatter<'_>,
    name: &str,
    qudits: &[i64],
    options: &LineOptions,
) -> fmt::Result {
    match qudits {
        [carrier] => write!(f, "{name}({carrier}")?,
        _ => write!(f, "{name}({qudits:?}")?,
    }
    if options.delay_ns != 0.0 {
        write!(f, ", delay_ns={}", PythonFloat(options.delay_ns))?;
    }
    if options.max_concurrent_tones != 1 {
        write!(f, ", max_concurrent_tones={}", options.max_concurrent_tones)?;
    }
    Ok(())
}

fn write_name_and_transition(f: &mut fmt::Formatter<'_>, options: &LineOptions) -> fmt::Result {
    write_value(f, "name", options.name.as_deref().map(PythonString))?;
    write_value(
        f,
        "transition",
        options.transition.as_ref().map(|pair| PythonTuple(pair)),
    )
}

fn write_value(
    f: &mut fmt::Formatter<'_>,
    key: &str,
    value: Option<impl fmt::Display>,
) -> fmt::Result {
    match value {
        Some(value) => write!(f, ", {key}={value}"),
        None => Ok(()),
    }
}

fn write_calibration(f: &mut fmt::Formatter<'_>, record: &Value) -> fmt::Result {
    let gate = record["gate"].as_str().unwrap_or_default();
    let (class, fields): (&str, &[&str]) = match gate {
        "x" | "x90" | "y" | "y90" => (
            "DragPulse",
            &[
                "duration_ns",
                "sigma_ns",
                "amplitude",
                "beta_ns",
                "phase_rad",
                "area_rad",
            ],
        ),
        "z" | "s" | "t" => ("VirtualZ", &["phase_rad"]),
        _ => return write!(f, "{}: {record}", PythonString(gate)),
    };
    if let (Some(lower), Some(upper)) = (
        record["transition"][0].as_u64(),
        record["transition"][1].as_u64(),
    ) {
        write!(
            f,
            "(<Gate.{}: {}>, ({lower}, {upper}))",
            gate.to_uppercase(),
            PythonString(gate)
        )?;
    } else {
        write!(f, "<Gate.{}: {}>", gate.to_uppercase(), PythonString(gate))?;
    }
    write!(f, ": {class}(")?;
    let mut separator = "";
    for &field in fields {
        let value = &record[field];
        let Some(number) = value.as_f64() else {
            continue;
        };
        if class == "DragPulse" && matches!(field, "phase_rad" | "beta_ns") && number == 0.0 {
            continue;
        }
        if let Some(integer) = value.as_i64() {
            write!(f, "{separator}{field}={integer}")?;
        } else {
            write!(f, "{separator}{field}={}", PythonFloat(number))?;
        }
        separator = ", ";
    }
    f.write_str(")")
}
