// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fmt, sync::Arc};

use cudaq_pulse_electronics::controller::line_error;

use super::LineError;
use crate::{Error, formatting::PythonString};

type MoveTiming = dyn Fn(&[Vec<f64>], &BTreeMap<i64, i64>, &BTreeMap<i64, i64>) -> Result<f64, Error>
    + Send
    + Sync;
type MovePath = dyn Fn(&[f64], &[f64], f64) -> Vec<f64> + Send + Sync;

/// Timing and trajectory rules for a controller line that moves carriers.
#[derive(Clone)]
#[doc = include_str!("../python_links/controller/MoveLine.md")]
pub struct MoveLine {
    name: Option<String>,
    timing: Arc<MoveTiming>,
    trajectory: Option<Arc<MovePath>>,
}

impl MoveLine {
    /// Define a named or unnamed move line and its shortest-duration rule.
    ///
    /// The rule returns a finite nonnegative duration in nanoseconds or a
    /// controller limit error when the requested move cannot be made.
    pub fn new(
        name: Option<&str>,
        shortest_ns: impl Fn(
            &[Vec<f64>],
            &BTreeMap<i64, i64>,
            &BTreeMap<i64, i64>,
        ) -> Result<f64, Error>
        + Send
        + Sync
        + 'static,
    ) -> Result<Self, LineError> {
        if name == Some("") {
            return Err(line_error("MoveLine name must not be empty".into()));
        }
        Ok(Self {
            name: name.map(str::to_owned),
            timing: Arc::new(shortest_ns),
            trajectory: None,
        })
    }

    /// The name used to choose this line when a controller has several.
    #[doc = include_str!("../python_links/controller/MoveLine/name.md")]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    pub(crate) fn same_rules(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.timing, &other.timing)
            && match (&self.trajectory, &other.trajectory) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }

    /// Give a trajectory for moves on this line, replacing linear interpolation.
    pub fn with_path(
        mut self,
        path: impl Fn(&[f64], &[f64], f64) -> Vec<f64> + Send + Sync + 'static,
    ) -> Self {
        self.trajectory = Some(Arc::new(path));
        self
    }

    /// The shortest duration in nanoseconds for these requested destinations.
    /// Coordinate lists are indexed by site and contain micrometres. `at`
    /// and `moving` map carrier IDs to the current and destination site IDs.
    #[doc = include_str!("../python_links/controller/MoveLine/shortest_ns.md")]
    pub fn shortest_ns(
        &self,
        positions: &[Vec<f64>],
        at: &BTreeMap<i64, i64>,
        moving: &BTreeMap<i64, i64>,
    ) -> Result<f64, Error> {
        (self.timing)(positions, at, moving)
    }

    /// The position at fraction `s` of the move time, in micrometres.
    /// Both endpoints and the result use the same number of coordinates.
    #[doc = include_str!("../python_links/controller/MoveLine/path.md")]
    pub fn path(&self, start: &[f64], end: &[f64], s: f64) -> Result<Vec<f64>, LineError> {
        if start.len() != end.len() {
            return Err(line_error(
                "move path endpoints must have the same dimension".into(),
            ));
        }
        let point = if let Some(trajectory) = &self.trajectory {
            trajectory(start, end, s)
        } else {
            start
                .iter()
                .zip(end)
                .map(|(&a, &b)| a + (b - a) * s)
                .collect()
        };
        if point.len() != start.len() || point.iter().any(|value| !value.is_finite()) {
            return Err(line_error(
                "move path must return a finite coordinate for every dimension".into(),
            ));
        }
        Ok(point)
    }
}

impl fmt::Debug for MoveLine {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MoveLine")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl fmt::Display for MoveLine {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.name() {
            Some(name) => write!(formatter, "MoveLine(name={})", PythonString(name)),
            None => formatter.write_str("MoveLine()"),
        }
    }
}
