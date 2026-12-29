// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt::{self, Display};

use super::{ConstantRate, LogWalk, OrnsteinUhlenbeck, RandomWalk, Telegraph};
use crate::{formatting::PythonFloat, units::Time};

impl Display for Telegraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        telegraph(f, self.low_fraction(), self.dwell_time())
    }
}

impl Display for OrnsteinUhlenbeck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        mean_reverting(
            f,
            "OrnsteinUhlenbeck",
            self.sigma(),
            self.correlation_time(),
        )
    }
}

impl Display for RandomWalk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        periodic(f, "RandomWalk", self.sigma(), self.per())
    }
}

impl Display for LogWalk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        periodic(f, "LogWalk", self.sigma(), self.per())
    }
}

impl Display for ConstantRate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        periodic(f, "ConstantRate", self.sigma(), self.per())
    }
}

#[doc(hidden)]
pub fn mean_reverting(
    f: &mut fmt::Formatter<'_>,
    name: &str,
    sigma: f64,
    time: &Time,
) -> fmt::Result {
    write!(
        f,
        "{name}(sigma={}, correlation_time={time})",
        PythonFloat(sigma)
    )
}

#[doc(hidden)]
pub fn telegraph(f: &mut fmt::Formatter<'_>, fraction: f64, dwell: &Time) -> fmt::Result {
    write!(
        f,
        "Telegraph(low_fraction={}, dwell_time={dwell})",
        PythonFloat(fraction)
    )
}

#[doc(hidden)]
pub fn periodic(f: &mut fmt::Formatter<'_>, name: &str, sigma: f64, per: &Time) -> fmt::Result {
    write!(f, "{name}(sigma={}, per={per})", PythonFloat(sigma))
}
