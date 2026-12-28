// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

use serde_json::Value;

use crate::{
    Error, Scheduled, Target,
    export::LineRole,
    formatting::{PythonFloat, write_python_tuple},
    module::AllocatedLine,
    system::tuning::{CouplingControl, FluxTuning, Table},
    target::line_carriers,
};

/// The tuning or exchange control that a scheduled coupling output reaches.
#[derive(Clone, Debug, PartialEq)]
pub enum ScheduledLineComponent {
    /// Measured frequency tuning of one carrier.
    TuningTable(Table),
    /// Circuit tuning of one carrier with external flux.
    FluxTuning(FluxTuning),
    /// Tunable exchange coupling between two carriers.
    CouplingControl(CouplingControl),
}

impl fmt::Display for ScheduledLineComponent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TuningTable(table) | Self::CouplingControl(CouplingControl::Table(table)) => {
                table.fmt(f)
            }
            Self::FluxTuning(tuning) => tuning.fmt(f),
            Self::CouplingControl(CouplingControl::Exchange(control)) => control.fmt(f),
        }
    }
}

/// One acquired line of a compiled program, in schedule event order.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/compiler/ScheduledLine.md")]
pub struct ScheduledLine {
    /// Line index used by the timed events.
    #[doc = include_str!("../python_links/compiler/ScheduledLine/index.md")]
    pub index: usize,
    /// Drive, readout, or coupling.
    #[doc = include_str!("../python_links/compiler/ScheduledLine/role.md")]
    pub role: LineRole,
    /// Carrier IDs in ascending order. An unresolved carrier uses `-1`.
    #[doc = include_str!("../python_links/compiler/ScheduledLine/qudits.md")]
    pub qudits: Vec<i64>,
    /// Zero-based index of the controller playing this output, when known.
    #[doc = include_str!("../python_links/compiler/ScheduledLine/controller.md")]
    pub controller: Option<usize>,
    /// All carriers on the controller's physical output, including shared ones.
    #[doc = include_str!("../python_links/compiler/ScheduledLine/output_qudits.md")]
    pub output_qudits: Option<Vec<i64>>,
    /// Calibrated output delay in nanoseconds, when the output has a controller.
    #[doc = include_str!("../python_links/compiler/ScheduledLine/delay_ns.md")]
    pub delay_ns: Option<f64>,
    /// Model component reached by a coupling line, when supplied by the target.
    #[doc = include_str!("../python_links/compiler/ScheduledLine/component.md")]
    pub component: Option<ScheduledLineComponent>,
    /// Calibrated coupling amplitude per volt, when declared.
    #[doc = include_str!("../python_links/compiler/ScheduledLine/amplitude_per_volt.md")]
    pub amplitude_per_volt: Option<f64>,
    /// Maximum voltage allowed on the coupling output, when declared.
    #[doc = include_str!("../python_links/compiler/ScheduledLine/max_volts.md")]
    pub max_volts: Option<f64>,
}

impl fmt::Display for ScheduledLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Line(index={}, role='{}', qudits=",
            self.index,
            role_name(self.role)
        )?;
        write_python_tuple(f, self.qudits.iter())?;
        if let Some(controller) = self.controller {
            write!(f, ", controller={controller}")?;
        }
        if let Some(qudits) = &self.output_qudits {
            f.write_str(", output_qudits=")?;
            write_python_tuple(f, qudits.iter())?;
        }
        if let Some(delay) = self.delay_ns {
            write!(f, ", delay_ns={}", PythonFloat(delay))?;
        }
        if let Some(component) = &self.component {
            write!(f, ", component={component}")?;
        }
        if let Some(amplitude) = self.amplitude_per_volt {
            write!(f, ", amplitude_per_volt={}", PythonFloat(amplitude))?;
        }
        if let Some(volts) = self.max_volts {
            write!(f, ", max_volts={}", PythonFloat(volts))?;
        }
        f.write_str(")")
    }
}

impl Scheduled {
    /// Read the line table in allocation order. A drive, readout, or wait in
    /// the schedule uses its line field as an index into this table.
    #[doc = include_str!("../python_links/compiler/Scheduled/lines.md")]
    pub fn lines(&self) -> Result<Vec<ScheduledLine>, Error> {
        Ok(self
            .module
            .allocated_lines()?
            .into_iter()
            .enumerate()
            .map(|(index, line)| describe_line(self.target(), index, line))
            .collect())
    }

    pub(crate) fn timeline_line_labels(&self) -> Result<Vec<String>, Error> {
        Ok(self
            .module
            .allocated_lines()?
            .into_iter()
            .map(|mut line| {
                let role = role_name(line.role);
                if line.role != LineRole::Coupling
                    && let Some((_, Some(output))) =
                        controller_output(self.target(), line.role, line.qudits[0], line.place)
                    && let Some(name) = output["name"].as_str()
                {
                    return format!("{role} {name}");
                }
                if line.role == LineRole::Drive {
                    line.qudits.truncate(1);
                }
                let carriers = line.qudits.iter().map(i64::to_string).collect::<Vec<_>>();
                format!("{role} q{}", carriers.join("-q"))
            })
            .collect())
    }
}

fn describe_line(target: &Target, index: usize, mut line: AllocatedLine) -> ScheduledLine {
    // The scheduled line identifies a broadcast by its anchor. The output
    // metadata names all of the controller's carriers on that output.
    if line.role == LineRole::Drive {
        line.qudits.truncate(1);
    }
    let mut row = ScheduledLine {
        index,
        role: line.role,
        qudits: line.qudits,
        controller: None,
        output_qudits: None,
        delay_ns: None,
        component: None,
        amplitude_per_volt: None,
        max_volts: None,
    };
    let qudit = row.qudits[0];
    if qudit < 0 {
        return row;
    }
    if row.role == LineRole::Coupling {
        row.component = target.line_component(&row.qudits).cloned();
        if let Some(output) = target
            .export_coupling_lines()
            .iter()
            .find(|output| line_carriers(output).eq(row.qudits.iter().copied()))
            && let Some(controller) = controller_index(&output["controller"])
        {
            let limits = &output["limits"];
            row.controller = Some(controller);
            row.output_qudits = Some(row.qudits.clone());
            row.delay_ns = Some(limits["delay_ns"].as_f64().unwrap_or_default());
            row.amplitude_per_volt = limits["amplitude_per_volt"].as_f64();
            row.max_volts = limits["max_volts"].as_f64();
        }
    } else if let Some((controller, output)) =
        controller_output(target, row.role, qudit, line.place)
    {
        row.controller = Some(controller);
        row.output_qudits = Some(output.map_or_else(
            || row.qudits.clone(),
            |output| {
                let mut qudits = line_carriers(output).collect::<Vec<_>>();
                qudits.sort_unstable();
                qudits
            },
        ));
        row.delay_ns = Some(
            output
                .and_then(|output| output["delay_ns"].as_f64())
                .unwrap_or_default(),
        );
    }
    row
}

fn role_name(role: LineRole) -> &'static str {
    match role {
        LineRole::Drive => "drive",
        LineRole::Readout => "readout",
        LineRole::Coupling => "coupling",
    }
}

fn controller_index(value: &Value) -> Option<usize> {
    usize::try_from(value.as_u64()?).ok()
}

fn controller_output(
    target: &Target,
    role: LineRole,
    qudit: i64,
    place: usize,
) -> Option<(usize, Option<&Value>)> {
    let control = target.export_control_system();
    let controllers = control["controllers"].as_array()?;
    if let [only] = controllers.as_slice()
        && ["drive_lines", "readout_lines"]
            .iter()
            .all(|field| only["limits"][*field].as_array().is_none_or(Vec::is_empty))
    {
        return Some((0, None));
    }
    let owner = control["line_owners"].as_array()?.iter().find(|line| {
        line["role"].as_str() == Some(role_name(role)) && line["qudit"].as_i64() == Some(qudit)
    })?;
    let index = controller_index(&owner["controller"])?;
    let field = match role {
        LineRole::Drive => "drive_lines",
        LineRole::Readout => "readout_lines",
        LineRole::Coupling => unreachable!("coupling outputs are declared separately"),
    };
    let output = controllers.get(index)?["limits"][field]
        .as_array()?
        .iter()
        .filter(|line| line_carriers(line).any(|carrier| carrier == qudit))
        .nth(place);
    Some((index, output))
}
