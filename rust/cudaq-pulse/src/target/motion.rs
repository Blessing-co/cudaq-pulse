// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use super::{Target, TargetError, invalid};
use crate::{Error, controller::MoveLine};

/// A move output published by a controller in a compile target.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct MoveLineConfiguration<'a> {
    /// Target-wide line index.
    pub index: i64,
    /// Name used to select the move output, when one is declared.
    pub name: Option<&'a str>,
    /// Timing and trajectory rules registered by the Rust host.
    pub rule: Option<&'a MoveLine>,
}

#[derive(Clone, Debug)]
pub(crate) struct MotionSettings {
    positions: Vec<Vec<f64>>,
    pub(crate) initial_sites: BTreeMap<i64, i64>,
    lines: BTreeMap<i64, MoveLine>,
}

impl MotionSettings {
    pub(crate) fn site_count(&self) -> usize {
        self.positions.len()
    }

    pub(crate) fn shortest_ns(
        &self,
        line: i64,
        at: &BTreeMap<i64, i64>,
        moving: &BTreeMap<i64, i64>,
    ) -> Option<Result<f64, Error>> {
        self.lines
            .get(&line)
            .map(|line| line.shortest_ns(&self.positions, at, moving))
    }
}

impl Target {
    /// Move outputs for a controller, in the order published by the target.
    ///
    /// Use [`Self::set_move_line`] to supply a published line's host rules.
    #[doc = include_str!("../python_links/Target/controller_move_lines.md")]
    pub fn controller_move_lines(
        &self,
        controller: usize,
    ) -> impl Iterator<Item = MoveLineConfiguration<'_>> {
        self.data.document["move_lines"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(move |line| {
                let owner = usize::try_from(line["controller"].as_u64()?).ok()?;
                if owner != controller {
                    return None;
                }
                let index = line["index"].as_i64().filter(|&index| index >= 0)?;
                Some(MoveLineConfiguration {
                    index,
                    name: line["name"].as_str(),
                    rule: self
                        .motion
                        .as_ref()
                        .and_then(|motion| motion.lines.get(&index)),
                })
            })
    }

    /// Specify the starting site of each movable carrier in an exported target.
    ///
    /// Targets built directly from a quantum system already know these sites.
    pub fn set_move_sites(
        &mut self,
        sites: impl IntoIterator<Item = (i64, i64)>,
    ) -> Result<(), TargetError> {
        let count = self.data.document["sites"].as_array().map_or(0, Vec::len);
        let mut occupied = BTreeSet::new();
        let mut placements = BTreeMap::new();
        for (qudit, site) in sites {
            if self.carrier_ids().binary_search(&qudit).is_err()
                || !usize::try_from(site).is_ok_and(|index| index < count)
            {
                return Err(invalid(format!(
                    "qudit {qudit} or site {site} is absent from the target"
                )));
            }
            if placements.insert(qudit, site).is_some() || !occupied.insert(site) {
                return Err(invalid(
                    "initial motion requires distinct carriers and sites",
                ));
            }
        }
        self.motion_settings()?.initial_sites = placements;
        Ok(())
    }

    /// Register a line's host-side timing rule.
    ///
    /// The rule receives site coordinates in micrometres, current carrier-to-site
    /// assignments and requested destinations. It returns the shortest move in
    /// nanoseconds or a controller limit error when the move cannot be made.
    pub fn set_move_rule(
        &mut self,
        line: Option<&str>,
        shortest_ns: impl Fn(
            &[Vec<f64>],
            &BTreeMap<i64, i64>,
            &BTreeMap<i64, i64>,
        ) -> Result<f64, Error>
        + Send
        + Sync
        + 'static,
    ) -> Result<(), TargetError> {
        self.set_move_line(
            MoveLine::new(line, shortest_ns).map_err(|error| invalid(error.to_string()))?,
        )
    }

    /// Attach timing and trajectory rules to a move line published by this target.
    /// With an unnamed rule, the target must publish exactly one move line.
    pub fn set_move_line(&mut self, line: MoveLine) -> Result<(), TargetError> {
        let index = self.resolve_move_line(line.name()).map_err(invalid)?;
        self.attach_move_rule(index, line)
    }

    pub(crate) fn attach_move_rule(
        &mut self,
        index: i64,
        line: MoveLine,
    ) -> Result<(), TargetError> {
        self.motion_settings()?.lines.insert(index, line);
        Ok(())
    }

    pub(super) fn same_move_rules(&self, other: &Self) -> bool {
        let left = self.motion.as_ref().map(|motion| &motion.lines);
        let right = other.motion.as_ref().map(|motion| &motion.lines);
        match (left, right) {
            (Some(left), Some(right)) => {
                left.len() == right.len()
                    && left
                        .iter()
                        .zip(right)
                        .all(|((i, a), (j, b))| i == j && a.same_rules(b))
            }
            (Some(lines), None) | (None, Some(lines)) => lines.is_empty(),
            (None, None) => true,
        }
    }

    /// Look up the rules attached to the target's named or only move line.
    pub fn move_line_rule(&self, name: Option<&str>) -> Result<Option<&MoveLine>, TargetError> {
        let index = self.resolve_move_line(name).map_err(invalid)?;
        Ok(self
            .motion
            .as_ref()
            .and_then(|motion| motion.lines.get(&index)))
    }

    pub(crate) fn resolve_move_line(&self, name: Option<&str>) -> Result<i64, &'static str> {
        let Some(lines) = self.data.document["move_lines"].as_array() else {
            return Err("the target does not publish move lines");
        };
        let line = match (name, lines.as_slice()) {
            (_, []) => return Err("the target has no move line"),
            (None, [line]) => line,
            (None, _) => return Err("the target has several move lines; select one by name"),
            (Some(name), _) => lines
                .iter()
                .find(|line| line["name"].as_str() == Some(name))
                .ok_or("the target does not publish this named move line")?,
        };
        line["index"]
            .as_i64()
            .filter(|&index| index >= 0)
            .ok_or("the selected move line has an invalid index")
    }

    fn motion_settings(&mut self) -> Result<&mut MotionSettings, TargetError> {
        if self.motion.is_none() {
            let positions: Vec<Vec<f64>> =
                serde_json::from_value(self.data.document["sites"].clone())
                    .map_err(TargetError::Json)?;
            if let Some(dimensions) = positions.first().map(Vec::len)
                && (!matches!(dimensions, 2 | 3)
                    || positions
                        .iter()
                        .any(|p| p.len() != dimensions || p.iter().any(|value| !value.is_finite())))
            {
                return Err(invalid(
                    "motion requires finite sites in two or three dimensions",
                ));
            }
            self.motion = Some(Arc::new(MotionSettings {
                positions,
                initial_sites: BTreeMap::new(),
                lines: BTreeMap::new(),
            }));
        }
        Ok(Arc::make_mut(
            self.motion.as_mut().expect("the motion settings exist"),
        ))
    }
}
