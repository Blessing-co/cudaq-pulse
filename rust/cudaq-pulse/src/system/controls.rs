// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;
use serde_json::Value;

use super::{CompileData, Problem, ProblemKind, QuantumSystem, SystemError};
use crate::classical::{Link, LinkError};
use crate::controller::{
    Capability, ControllerSettings, CouplingLine, DriveLine, LineError, MoveLine, Processor,
    ProcessorError, ReadoutLine, UpdateBus, UpdateBusError,
};
use crate::formatting::PythonString;

mod display;

/// The loaded control configuration and its controller and link order.
#[derive(Clone, Copy)]
#[doc = include_str!("../python_links/system/ControlSystem.md")]
pub struct ControlSystem<'a> {
    record: &'a Value,
    link_order: &'a [String],
    controller_move_rules: &'a BTreeMap<usize, Vec<MoveLine>>,
}

/// One controller's loaded settings and physical line configuration.
#[derive(Clone, Copy, Debug)]
#[doc = include_str!("../python_links/system/ControllerConfiguration.md")]
pub struct ControllerConfiguration<'a> {
    record: &'a Value,
    move_lines: &'a [MoveLine],
}

/// A named backend or the identity of a bound backend instance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BackendReference<'a> {
    /// The backend's registered name.
    pub name: &'a str,
    /// The instance ID when the system file binds a specific backend.
    pub id: Option<&'a str>,
}

impl QuantumSystem {
    /// Look up the control-system configuration as typed views.
    pub fn control_configuration(&self) -> Option<ControlSystem<'_>> {
        Some(ControlSystem {
            record: self.control_system()?,
            link_order: &self.link_order,
            controller_move_rules: &self.controller_move_rules,
        })
    }

    /// Copy an inline system with one controller's coupling outputs replaced.
    ///
    /// The outputs are ordered by carrier set. Passing an empty collection
    /// clears the controller's explicit coupling lines.
    #[doc = include_str!("../python_links/system/QuantumSystem/with_controller_coupling_lines.md")]
    pub fn with_controller_coupling_lines(
        &self,
        controller: usize,
        lines: impl IntoIterator<Item = CouplingLine>,
    ) -> Result<Self, SystemError> {
        let mut updated = self.clone();
        super::reader::replace_coupling_lines(&mut updated, controller, lines)?;
        Ok(updated.with_replacement_source())
    }

    /// Copy an inline system with one controller's move rules replaced.
    ///
    /// Move lines keep their declaration order. The compile target publishes
    /// their names and positions, and the executable rules stay in memory.
    pub fn with_controller_move_lines(
        &self,
        controller: usize,
        lines: impl IntoIterator<Item = MoveLine>,
    ) -> Result<Self, SystemError> {
        let problem = |kind, message: String| {
            SystemError::Definition(vec![Problem {
                path: format!("control_system.controllers[{controller}].move_lines"),
                kind,
                message,
                value: None,
                fix: None,
            }])
        };
        if !matches!(&self.compile_data, CompileData::Inline(_)) {
            return Err(problem(
                ProblemKind::Unsupported,
                "move outputs can be replaced on inline systems".into(),
            ));
        }
        if self
            .control_configuration()
            .and_then(|control| control.controller(controller))
            .is_none()
        {
            return Err(problem(
                ProblemKind::Invalid,
                "controller is outside the system".into(),
            ));
        }
        let lines: Vec<_> = lines.into_iter().collect();
        let mut names = BTreeSet::new();
        if let Some(name) = lines
            .iter()
            .filter_map(MoveLine::name)
            .find(|name| !names.insert(*name))
        {
            return Err(problem(
                ProblemKind::Invalid,
                format!(
                    "Controller.move_lines names the line {} twice",
                    PythonString(name)
                ),
            ));
        }
        let mut updated = self.clone();
        if lines.is_empty() {
            updated.controller_move_rules.remove(&controller);
        } else {
            updated.controller_move_rules.insert(controller, lines);
        }
        Ok(updated.with_replacement_source())
    }

    pub(super) fn authored_move_lines(&self) -> impl Iterator<Item = (usize, &MoveLine)> {
        self.controller_move_rules
            .iter()
            .flat_map(|(&controller, lines)| lines.iter().map(move |line| (controller, line)))
    }
}

impl<'a> ControlSystem<'a> {
    /// The controller and link records in system-file form.
    #[doc = include_str!("../python_links/system/ControlSystem/as_dict.md")]
    pub fn as_dict(&self) -> Value {
        super::target::system_control(self.record)
    }

    /// Controller configurations in program controller order.
    #[doc = include_str!("../python_links/system/ControlSystem/controllers.md")]
    pub fn controllers(&self) -> impl Iterator<Item = ControllerConfiguration<'a>> {
        let rules = self.controller_move_rules;
        records(self.record, "controllers")
            .enumerate()
            .map(move |(index, record)| ControllerConfiguration {
                record,
                move_lines: rules.get(&index).map_or(&[], Vec::as_slice),
            })
    }

    /// Look up one controller by its zero-based index.
    pub fn controller(&self, index: usize) -> Option<ControllerConfiguration<'a>> {
        Some(ControllerConfiguration {
            record: self.record["controllers"].get(index)?,
            move_lines: self
                .controller_move_rules
                .get(&index)
                .map_or(&[], Vec::as_slice),
        })
    }

    /// The configured classical links, in the order that assigns their link IDs.
    #[doc = include_str!("../python_links/system/ControlSystem/links.md")]
    pub fn links(&self) -> impl Iterator<Item = Result<(&'a str, Link), LinkError>> {
        self.link_order.iter().filter_map(move |name| {
            let record = self.record["links"].get(name)?;
            Some(self.decode_link(record).map(|link| (name.as_str(), link)))
        })
    }

    /// Look up a classical service link by name.
    pub fn link(&self, name: &str) -> Result<Option<Link>, LinkError> {
        self.record["links"]
            .get(name)
            .map(|record| self.decode_link(record))
            .transpose()
    }

    fn decode_link(&self, record: &Value) -> Result<Link, LinkError> {
        let mut link = Link::from_dict(record)?;
        if let Some(records) = link.controllers().and_then(|indices| {
            indices
                .iter()
                .map(|&index| {
                    self.controller(index)
                        .map(|controller| controller.record.clone())
                })
                .collect()
        }) {
            link.set_display_controllers(records);
        }
        Ok(link)
    }

    /// Resolve a configured link name to its program link index.
    pub fn link_index(&self, name: &str) -> Option<u32> {
        let index = self.link_order.iter().position(|link| link == name)?;
        u32::try_from(index).ok()
    }

    /// Maximum simultaneously driven lines, if the system imposes a limit.
    #[doc = include_str!("../python_links/system/ControlSystem/max_concurrent_drives.md")]
    pub fn max_concurrent_drives(&self) -> Option<u64> {
        self.record["max_concurrent_drives"].as_u64()
    }

    /// Maximum simultaneous readout lines, if the system imposes a limit.
    #[doc = include_str!("../python_links/system/ControlSystem/max_concurrent_readouts.md")]
    pub fn max_concurrent_readouts(&self) -> Option<u64> {
        self.record["max_concurrent_readouts"].as_u64()
    }

    /// Extra program cycles between lines on the same scheduling lane.
    #[doc = include_str!("../python_links/system/ControlSystem/line_switch_penalty_cycles.md")]
    pub fn line_switch_penalty_cycles(&self) -> u64 {
        self.record["line_switch_penalty_cycles"]
            .as_u64()
            .unwrap_or(0)
    }

    /// Shared reference clock in gigahertz, if configured.
    #[doc = include_str!("../python_links/system/ControlSystem/reference_clock_ghz.md")]
    pub fn reference_clock_ghz(&self) -> Option<f64> {
        self.record["reference_clock_ghz"].as_f64()
    }
}

impl<'a> ControllerConfiguration<'a> {
    pub(crate) fn from_record(record: &'a Value) -> Self {
        Self {
            record,
            move_lines: &[],
        }
    }

    /// Serialize this controller's wiring, limits, and settings.
    #[doc = include_str!("../python_links/system/ControllerConfiguration/as_dict.md")]
    pub fn as_dict(&self) -> Value {
        super::target::system_controller(self.record)
    }

    /// Backend identity recorded for this controller, if configured.
    #[doc = include_str!("../python_links/system/ControllerConfiguration/backend.md")]
    pub fn backend(&self) -> Option<BackendReference<'a>> {
        let backend = &self.record["backend"];
        if let Some(name) = backend.as_str() {
            Some(BackendReference { name, id: None })
        } else {
            Some(BackendReference {
                name: backend["name"].as_str()?,
                id: Some(backend["id"].as_str()?),
            })
        }
    }

    /// Explicit supported capabilities in declaration order. An omitted list
    /// allows every capability.
    #[doc = include_str!("../python_links/system/ControllerConfiguration/supports.md")]
    pub fn supports(&self) -> Option<Vec<Capability>> {
        let supports = self.record.get("supports")?.as_array()?;
        Some(
            supports
                .iter()
                .map(|record| {
                    Capability::deserialize(record).expect("validated controller capability")
                })
                .collect(),
        )
    }

    /// Whether the capability is allowed by this controller's configuration.
    #[doc = include_str!("../python_links/system/ControllerConfiguration/supports_capability.md")]
    pub fn supports_capability(&self, capability: Capability) -> bool {
        self.record["supports"].as_array().is_none_or(|supports| {
            supports
                .iter()
                .any(|name| name.as_str() == Some(capability.as_str()))
        })
    }

    /// Configured detector indices by physical carrier ID.
    #[doc = include_str!("../python_links/system/ControllerConfiguration/detectors.md")]
    pub fn detectors(&self) -> BTreeMap<i64, i64> {
        self.record
            .get("detectors")
            .map_or_else(BTreeMap::new, |value| {
                BTreeMap::deserialize(value).expect("validated detector indices")
            })
    }

    /// Per-line instruction limits for drive, readout, and coupling outputs.
    #[doc = include_str!("../python_links/system/ControllerConfiguration/max_line_instructions.md")]
    pub fn max_line_instructions(&self) -> BTreeMap<String, u64> {
        self.record
            .get("max_line_instructions")
            .map_or_else(BTreeMap::new, |value| {
                BTreeMap::deserialize(value).expect("validated line instruction limits")
            })
    }

    /// Load scalar settings and their defaults for this controller.
    pub fn settings(&self) -> Result<ControllerSettings, SystemError> {
        ControllerSettings::deserialize(self.record).map_err(SystemError::Json)
    }

    /// Explicit drive-line records in declaration order.
    #[doc = include_str!("../python_links/system/ControllerConfiguration/drive_lines.md")]
    pub fn drive_lines(&self) -> impl Iterator<Item = Result<DriveLine, LineError>> + '_ {
        records(self.record, "drive_lines").map(DriveLine::from_dict)
    }

    /// Explicit readout-line records in declaration order.
    #[doc = include_str!("../python_links/system/ControllerConfiguration/readout_lines.md")]
    pub fn readout_lines(&self) -> impl Iterator<Item = Result<ReadoutLine, LineError>> + '_ {
        records(self.record, "readout_lines").map(ReadoutLine::from_dict)
    }

    /// Explicit coupling outputs in controller declaration order.
    #[doc = include_str!("../python_links/system/ControllerConfiguration/coupling_lines.md")]
    pub fn coupling_lines(&self) -> impl Iterator<Item = Result<CouplingLine, LineError>> + '_ {
        records(self.record, "coupling_lines").map(CouplingLine::from_dict)
    }

    /// Authored motion rules in this controller's declaration order.
    pub fn move_lines(&self) -> &'a [MoveLine] {
        self.move_lines
    }

    /// The controller's shared update buses in declaration order.
    #[doc = include_str!("../python_links/system/ControllerConfiguration/update_buses.md")]
    pub fn update_buses(&self) -> impl Iterator<Item = Result<UpdateBus, UpdateBusError>> + '_ {
        records(self.record, "update_buses")
            .map(cudaq_pulse_electronics::controller::update_bus_from_record)
    }

    /// Classical processors in controller declaration order.
    #[doc = include_str!("../python_links/system/ControllerConfiguration/processors.md")]
    pub fn processors(&self) -> impl Iterator<Item = Result<Processor, ProcessorError>> + '_ {
        records(self.record, "processors").map(Processor::from_dict)
    }
}

fn records<'a>(record: &'a Value, key: &str) -> impl Iterator<Item = &'a Value> {
    record[key].as_array().into_iter().flatten()
}
