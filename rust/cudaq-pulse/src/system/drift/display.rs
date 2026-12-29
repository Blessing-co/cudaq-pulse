// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashMap,
    fmt::{self, Display},
};

use cudaq_pulse_electronics::drift::{
    mean_reverting, periodic, qudit_parameter_field, readout_parameter_field, telegraph,
};

use super::{Drift, DriftLaw, DriftParameter, DriftedSystem, ParameterDrift};
use crate::formatting::{PythonOption, PythonString};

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
                Qudit(carrier, field) => {
                    (laws.group(QuditKey(carrier)), qudit_parameter_field(field))
                }
                DriveAmplitudeScale(carrier) => (
                    laws.group(QuditKey(carrier)).group(Field("drive")),
                    "amplitude_scale_rad_per_ns",
                ),
                Readout(carrier, field) => (
                    laws.group(QuditKey(carrier)).group(Field("readout")),
                    readout_parameter_field(field),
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
