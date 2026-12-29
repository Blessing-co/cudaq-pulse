// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashMap,
    fmt::{self, Display},
};

use super::{
    ConstantRate, Drift, DriftLaw, DriftParameter, DriftedSystem, LogWalk, OrnsteinUhlenbeck,
    ParameterDrift, RandomWalk, Telegraph,
};
use crate::{
    Time,
    formatting::{PythonFloat, PythonOption, PythonString},
};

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

impl Display for DriftLaw {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OrnsteinUhlenbeck {
                sigma,
                correlation_time,
            } => mean_reverting(f, "OrnsteinUhlenbeck", *sigma, correlation_time),
            Self::RelativeOrnsteinUhlenbeck {
                sigma,
                correlation_time,
            } => mean_reverting(f, "RelativeOrnsteinUhlenbeck", *sigma, correlation_time),
            Self::Telegraph {
                low_fraction,
                dwell,
            } => telegraph(f, *low_fraction, dwell),
            Self::RandomWalk { sigma, per } => periodic(f, "RandomWalk", *sigma, per),
            Self::LogWalk { sigma, per } => periodic(f, "LogWalk", *sigma, per),
            Self::ConstantRate { sigma, per } => periodic(f, "ConstantRate", *sigma, per),
        }
    }
}

impl Display for Drift {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut laws = LawMapping::default();
        for (parameter, law) in self.laws() {
            use DriftKey::{Field, Pair, Qudit as QuditKey, Stage};
            use DriftParameter::*;
            let (mapping, name) = match parameter {
                Qudit(carrier, field) => (laws.group(QuditKey(carrier)), field.field()),
                DriveAmplitudeScale(carrier) => (
                    laws.group(QuditKey(carrier)).group(Field("drive")),
                    "amplitude_scale_rad_per_ns",
                ),
                Readout(carrier, field) => (
                    laws.group(QuditKey(carrier)).group(Field("readout")),
                    field.field(),
                ),
                AmplifierGain(carrier, stage) | AmplifierNoiseTemperature(carrier, stage) => {
                    let name = if matches!(parameter, AmplifierGain(..)) {
                        "gain_db"
                    } else {
                        "noise_temperature_k"
                    };
                    (
                        laws.group(QuditKey(carrier))
                            .group(Field("readout"))
                            .group(Field("amplifiers"))
                            .group(Stage(stage)),
                        name,
                    )
                }
                CouplingStrength(pair) => (laws.group(Pair(pair)), "strength_hz"),
            };
            mapping.fields.push((Field(name), LawEntry::Law(law)));
        }
        write!(f, "Drift({laws}, seed={})", self.seed())
    }
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum DriftKey {
    Qudit(i64),
    Pair([i64; 2]),
    Stage(usize),
    Field(&'static str),
}

impl Display for DriftKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Qudit(carrier) => carrier.fmt(f),
            Self::Pair([first, second]) => write!(f, "({first}, {second})"),
            Self::Stage(stage) => stage.fmt(f),
            Self::Field(name) => PythonString(name).fmt(f),
        }
    }
}

enum LawEntry<'a> {
    Group(LawMapping<'a>),
    Law(&'a DriftLaw),
}

#[derive(Default)]
struct LawMapping<'a> {
    fields: Vec<(DriftKey, LawEntry<'a>)>,
    groups: HashMap<DriftKey, usize>,
}

impl<'a> LawMapping<'a> {
    fn group(&mut self, key: DriftKey) -> &mut Self {
        let index = *self.groups.entry(key).or_insert_with(|| {
            let index = self.fields.len();
            self.fields.push((key, LawEntry::Group(Self::default())));
            index
        });
        let LawEntry::Group(group) = &mut self.fields[index].1 else {
            unreachable!("the group index only refers to group entries");
        };
        group
    }
}

impl Display for LawMapping<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("{")?;
        for (index, (key, value)) in self.fields.iter().enumerate() {
            if index != 0 {
                f.write_str(", ")?;
            }
            write!(f, "{key}: ")?;
            match value {
                LawEntry::Group(group) => group.fmt(f)?,
                LawEntry::Law(law) => law.fmt(f)?,
            }
        }
        f.write_str("}")
    }
}

impl Display for ParameterDrift {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ParameterDrift(frequency={}, t1={}, amplitude={})",
            PythonOption(self.frequency()),
            PythonOption(self.t1()),
            PythonOption(self.amplitude())
        )
    }
}

impl Display for DriftedSystem<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let system = self.calibrated();
        let count = system.layout().len();
        let units = if count == 1 { "qudit" } else { "qudits" };
        write!(
            f,
            "<QuantumSystem {} ({count} {units}) at drift age {}>",
            system.name(),
            self.age()
        )
    }
}

fn mean_reverting(f: &mut fmt::Formatter<'_>, name: &str, sigma: f64, time: &Time) -> fmt::Result {
    write!(
        f,
        "{name}(sigma={}, correlation_time={time})",
        PythonFloat(sigma)
    )
}

fn telegraph(f: &mut fmt::Formatter<'_>, fraction: f64, dwell: &Time) -> fmt::Result {
    write!(
        f,
        "Telegraph(low_fraction={}, dwell_time={dwell})",
        PythonFloat(fraction)
    )
}

fn periodic(f: &mut fmt::Formatter<'_>, name: &str, sigma: f64, per: &Time) -> fmt::Result {
    write!(f, "{name}(sigma={}, per={per})", PythonFloat(sigma))
}
