// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Interpolate measured qudit frequencies and coupling exchange strengths.

use std::{collections::BTreeMap, fmt};

use serde_json::{Value, json};

use super::{CompileData, Coupling, Frequency, Problem, ProblemKind, QuantumSystem, SystemError};
use crate::{
    formatting::{PythonFloat, PythonString, PythonTuple, write_python_tuple},
    simulation::Complex64,
};

mod circuit;
mod flux;
mod pair;
pub use circuit::TransmonCircuit;
pub use flux::FluxTuning;
pub use pair::{ChargeCoupledPair, anchored_charge_coupling_hz};

/// A tuning curve could not be constructed or evaluated.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum TuningError {
    /// A measured curve needs a value at each of at least two amplitudes.
    SizeMismatch {
        /// Number of amplitudes supplied.
        amplitudes: usize,
        /// Number of measured values supplied.
        values: usize,
    },
    /// The amplitudes must be finite and strictly increasing.
    InvalidAmplitudes,
    /// The amplitudes do not span the idle point, zero.
    MissingIdlePoint,
    /// All measured values must be finite.
    NonfiniteValues,
    /// An exchange control requires a unit name.
    MissingUnit,
    /// A circuit parameter or flux offset is outside its physical range.
    InvalidFluxParameter(&'static str),
    /// A frequency falls outside the interval between the two sweet spots.
    FrequencyOutsideRange(f64),
    /// The circuit spectrum could not be computed.
    Spectrum(String),
    /// A circuit eigensystem requested more or fewer charge-basis levels than available.
    InvalidLevelCount(usize),
    /// The pair's charge-coupling strength is nonfinite.
    NonfiniteChargeCoupling,
    /// The requested avoided-crossing coupling must be positive and finite.
    InvalidAnchor,
    /// The modeled avoided crossing has no usable splitting.
    DegenerateCrossing,
    /// A requested drive amplitude lies outside the measured curve.
    OutsideTable {
        /// The amplitude on the table's real axis.
        amplitude: f64,
        /// Minimum calibrated amplitude.
        minimum: f64,
        /// Maximum calibrated amplitude.
        maximum: f64,
    },
}

impl fmt::Display for TuningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeMismatch { amplitudes, values } => {
                write!(f, "gives {amplitudes} amplitudes and {values} values")
            }
            Self::InvalidAmplitudes => f.write_str("amplitudes must be finite and increasing"),
            Self::MissingIdlePoint => {
                f.write_str("amplitudes do not span the idle point, amplitude 0")
            }
            Self::NonfiniteValues => f.write_str("values must be finite (Hz)"),
            Self::MissingUnit => f.write_str("name the unit of an amplitude, as \"volt\""),
            Self::InvalidFluxParameter(field) => write!(f, "invalid flux tuning parameter {field}"),
            Self::FrequencyOutsideRange(hz) => {
                write!(f, "{} Hz is outside the tuning range", PythonFloat(*hz))
            }
            Self::Spectrum(message) => f.write_str(message),
            Self::InvalidLevelCount(level_count) => {
                write!(f, "invalid circuit level count {level_count}")
            }
            Self::NonfiniteChargeCoupling => f.write_str("charge coupling must be finite"),
            Self::InvalidAnchor => f.write_str("the measured coupling must be positive and finite"),
            Self::DegenerateCrossing => f.write_str("the avoided crossing has no usable splitting"),
            Self::OutsideTable {
                amplitude,
                minimum,
                maximum,
            } => write!(
                f,
                "the table is given from {} to {}; {} is outside it",
                PythonFloat(*minimum),
                PythonFloat(*maximum),
                PythonFloat(*amplitude)
            ),
        }
    }
}

impl std::error::Error for TuningError {}

/// A frequency or exchange strength measured at a series of drive amplitudes.
#[doc = include_str!("../python_links/system/tuning/Table.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    amplitudes: Vec<f64>,
    values: Vec<f64>,
    source: String,
}

impl Table {
    /// Validate samples in increasing amplitude order, including the idle point.
    #[doc = include_str!("../python_links/system/tuning/Table/new.md")]
    pub fn new(
        amplitudes: Vec<f64>,
        values: Vec<f64>,
        source: impl Into<String>,
    ) -> Result<Self, TuningError> {
        if amplitudes.len() < 2 || amplitudes.len() != values.len() {
            return Err(TuningError::SizeMismatch {
                amplitudes: amplitudes.len(),
                values: values.len(),
            });
        }
        if amplitudes.iter().any(|value| !value.is_finite())
            || amplitudes.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(TuningError::InvalidAmplitudes);
        }
        if amplitudes[0] > 0.0 || amplitudes[amplitudes.len() - 1] < 0.0 {
            return Err(TuningError::MissingIdlePoint);
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(TuningError::NonfiniteValues);
        }
        Ok(Self {
            amplitudes,
            values,
            source: source.into(),
        })
    }

    /// Measured drive amplitudes in increasing order.
    #[doc = include_str!("../python_links/system/tuning/Table/amplitudes.md")]
    pub fn amplitudes(&self) -> &[f64] {
        &self.amplitudes
    }

    /// Value in hertz at each corresponding amplitude.
    #[doc = include_str!("../python_links/system/tuning/Table/values.md")]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Provenance of the measurements.
    #[doc = include_str!("../python_links/system/tuning/Table/source.md")]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Interpolate linearly at a signed real amplitude.
    pub fn at(&self, amplitude: f64) -> Result<f64, TuningError> {
        let last = self.amplitudes.len() - 1;
        let minimum = self.amplitudes[0];
        let maximum = self.amplitudes[last];
        if amplitude < minimum || amplitude > maximum {
            return Err(TuningError::OutsideTable {
                amplitude,
                minimum,
                maximum,
            });
        }
        if amplitude.is_nan() {
            return Ok(amplitude);
        }
        let right = self
            .amplitudes
            .partition_point(|sample| *sample <= amplitude);
        let left = right - 1;
        let x0 = self.amplitudes[left];
        let y0 = self.values[left];
        if amplitude == x0 {
            return Ok(y0);
        }
        let x1 = self.amplitudes[right];
        let y1 = self.values[right];
        let slope = (y1 - y0) / (x1 - x0);
        let value = (amplitude - x0) * slope + y0;
        if !value.is_nan() {
            return Ok(value);
        }
        // Use the other endpoint when an intermediate difference overflowed.
        let value = (amplitude - x1) * slope + y1;
        Ok(if value.is_nan() && y0 == y1 {
            y0
        } else {
            value
        })
    }

    /// Interpolate at the magnitude of a non-real amplitude and restore its phase.
    /// A real amplitude is interpolated with its original sign.
    pub fn at_complex(&self, amplitude: Complex64) -> Result<Complex64, TuningError> {
        if amplitude.imaginary == 0.0 {
            return Ok(Complex64::new(self.at(amplitude.real)?, 0.0));
        }
        let value = self.at(amplitude.real.hypot(amplitude.imaginary))?;
        let (sin, cos) = amplitude.imaginary.atan2(amplitude.real).sin_cos();
        Ok(Complex64::new(value * cos, value * sin))
    }
}

impl fmt::Display for Table {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Table(amplitudes=")?;
        write_python_tuple(f, self.amplitudes.iter().copied().map(PythonFloat))?;
        f.write_str(", values=")?;
        write_python_tuple(f, self.values.iter().copied().map(PythonFloat))?;
        write_source(f, &self.source)
    }
}

/// The exchange of a coupled pair as its independent control changes.
#[doc = include_str!("../python_links/system/tuning/ExchangeControl.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct ExchangeControl {
    unit: String,
    table: Table,
}

impl ExchangeControl {
    /// Validate the exchange curve for amplitudes in `unit`.
    #[doc = include_str!("../python_links/system/tuning/ExchangeControl/new.md")]
    pub fn new(
        unit: impl Into<String>,
        amplitudes: Vec<f64>,
        exchange_hz: Vec<f64>,
        source: impl Into<String>,
    ) -> Result<Self, TuningError> {
        let unit = unit.into();
        if unit.is_empty() {
            return Err(TuningError::MissingUnit);
        }
        Ok(Self {
            unit,
            table: Table::new(amplitudes, exchange_hz, source)?,
        })
    }

    /// Unit in which amplitudes were measured.
    #[doc = include_str!("../python_links/system/tuning/ExchangeControl/unit.md")]
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Known amplitudes in increasing order.
    #[doc = include_str!("../python_links/system/tuning/ExchangeControl/amplitudes.md")]
    pub fn amplitudes(&self) -> &[f64] {
        self.table.amplitudes()
    }

    /// Measured exchange strengths in hertz.
    #[doc = include_str!("../python_links/system/tuning/ExchangeControl/exchange_hz.md")]
    pub fn exchange_hz(&self) -> &[f64] {
        self.table.values()
    }

    /// Provenance of the measurements.
    #[doc = include_str!("../python_links/system/tuning/ExchangeControl/source.md")]
    pub fn source(&self) -> &str {
        self.table.source()
    }

    /// Evaluate the exchange of the two qudits at a signed amplitude.
    #[doc = include_str!("../python_links/system/tuning/ExchangeControl/at.md")]
    pub fn at(&self, amplitude: f64) -> Result<CouplingPoint<f64>, TuningError> {
        Ok(CouplingPoint::exchange(self.table.at(amplitude)?))
    }

    /// Evaluate the exchange for a drive with a phase.
    pub fn at_complex(
        &self,
        amplitude: Complex64,
    ) -> Result<CouplingPoint<Complex64>, TuningError> {
        Ok(CouplingPoint::exchange(self.table.at_complex(amplitude)?))
    }
}

impl fmt::Display for ExchangeControl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ExchangeControl(unit={}, amplitudes=",
            PythonString(&self.unit)
        )?;
        write_python_tuple(f, self.amplitudes().iter().copied().map(PythonFloat))?;
        f.write_str(", exchange_hz=")?;
        write_python_tuple(f, self.exchange_hz().iter().copied().map(PythonFloat))?;
        write_source(f, self.source())
    }
}

fn write_source(f: &mut fmt::Formatter<'_>, source: &str) -> fmt::Result {
    if !source.is_empty() {
        write!(f, ", source={}", PythonString(source))?;
    }
    f.write_str(")")
}

/// The frequencies and exchange strengths of a pair at one control amplitude.
#[doc = include_str!("../python_links/system/tuning/CouplingPoint.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct CouplingPoint<T = f64> {
    /// Transition frequencies in hertz by qudit.
    #[doc = include_str!("../python_links/system/tuning/CouplingPoint/frequencies_hz.md")]
    pub frequencies_hz: BTreeMap<i64, T>,
    /// Anharmonicities in hertz by qudit.
    #[doc = include_str!("../python_links/system/tuning/CouplingPoint/anharmonicities_hz.md")]
    pub anharmonicities_hz: BTreeMap<i64, T>,
    /// Exchange between the one-excitation states of the pair, in hertz.
    #[doc = include_str!("../python_links/system/tuning/CouplingPoint/exchange_hz.md")]
    pub exchange_hz: T,
    /// Exchange strengths in hertz by pairs of coupled-qudit levels.
    #[doc = include_str!("../python_links/system/tuning/CouplingPoint/exchanges_hz.md")]
    pub exchanges_hz: BTreeMap<([usize; 2], [usize; 2]), T>,
}

impl<T: Copy> CouplingPoint<T> {
    fn exchange(exchange_hz: T) -> Self {
        Self {
            frequencies_hz: BTreeMap::new(),
            anharmonicities_hz: BTreeMap::new(),
            exchange_hz,
            exchanges_hz: BTreeMap::from([(([0, 1], [1, 0]), exchange_hz)]),
        }
    }
}

impl fmt::Display for CouplingPoint<f64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_coupling_point(f, self, |&value| PythonFloat(value))
    }
}

impl fmt::Display for CouplingPoint<Complex64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_coupling_point(f, self, |&value| PythonComplex(value))
    }
}

fn write_coupling_point<T, D: fmt::Display>(
    f: &mut fmt::Formatter<'_>,
    point: &CouplingPoint<T>,
    number: impl Fn(&T) -> D,
) -> fmt::Result {
    f.write_str("CouplingPoint(frequencies_hz=")?;
    write_mapping(
        f,
        point.frequencies_hz.iter().map(|(id, hz)| (id, number(hz))),
    )?;
    f.write_str(", anharmonicities_hz=")?;
    write_mapping(
        f,
        point
            .anharmonicities_hz
            .iter()
            .map(|(id, hz)| (id, number(hz))),
    )?;
    write!(
        f,
        ", exchange_hz={}, exchanges_hz=",
        number(&point.exchange_hz)
    )?;
    write_mapping(
        f,
        point
            .exchanges_hz
            .iter()
            .map(|(([a, b], [c, d]), hz)| (format!("(({a}, {b}), ({c}, {d}))"), number(hz))),
    )?;
    f.write_str(")")
}

fn write_mapping(
    f: &mut fmt::Formatter<'_>,
    entries: impl Iterator<Item = (impl fmt::Display, impl fmt::Display)>,
) -> fmt::Result {
    f.write_str("{")?;
    for (index, (key, value)) in entries.enumerate() {
        if index != 0 {
            f.write_str(", ")?;
        }
        write!(f, "{key}: {value}")?;
    }
    f.write_str("}")
}

struct PythonComplex(Complex64);

impl fmt::Display for PythonComplex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn component(value: f64) -> String {
            let mut text = PythonFloat(value).to_string();
            if text.ends_with(".0") {
                text.truncate(text.len() - 2);
            }
            text
        }

        let Complex64 { real, imaginary } = self.0;
        let imag = component(imaginary);
        if real == 0.0 && !real.is_sign_negative() {
            return write!(f, "{imag}j");
        }
        let sign = if imag.starts_with('-') { "" } else { "+" };
        write!(f, "({}{sign}{imag}j)", component(real))
    }
}

/// A coupling control in the form given by the quantum-system file.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum CouplingControl {
    /// An exchange curve with a named amplitude unit.
    Exchange(ExchangeControl),
    /// A table of coupling strengths in hertz.
    Table(Table),
}

impl CouplingControl {
    /// Exchange strength in hertz at a signed amplitude.
    pub fn exchange_at(&self, amplitude: f64) -> Result<f64, TuningError> {
        self.table().at(amplitude)
    }

    /// Exchange strength in hertz at an amplitude with a phase.
    pub fn exchange_at_complex(&self, amplitude: Complex64) -> Result<Complex64, TuningError> {
        self.table().at_complex(amplitude)
    }

    pub(crate) fn table(&self) -> &Table {
        match self {
            Self::Exchange(control) => &control.table,
            Self::Table(table) => table,
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct SystemCurves {
    pub(super) qudits: BTreeMap<i64, QuditTuning>,
    pub(super) controls: BTreeMap<[i64; 2], CouplingControl>,
    pub(super) charges: BTreeMap<[i64; 2], f64>,
}

#[derive(Clone)]
pub(super) enum QuditTuning {
    Table(Table),
    Flux(FluxTuning),
}

impl SystemCurves {
    pub(super) fn write(&self, fields: &mut Value, couplings: &[Coupling]) {
        if !self.qudits.is_empty() {
            fields["tunings"] = Value::Array(
                self.qudits
                    .iter()
                    .map(|(&qudit, tuning)| match tuning {
                        QuditTuning::Table(table) => json!({
                            "qudit": qudit, "kind": "table", "amplitudes": table.amplitudes,
                            "values": table.values, "source": table.source,
                        }),
                        QuditTuning::Flux(flux) => json!({
                            "qudit": qudit, "kind": "flux", "ec_hz": flux.ec_hz(),
                            "ej_max_hz": flux.ej_max_hz(), "asymmetry": flux.asymmetry(),
                            "idle_flux": flux.idle_flux(), "source": flux.source(),
                        }),
                    })
                    .collect(),
            );
        }
        if !self.controls.is_empty() {
            fields["controls"] = Value::Array(couplings.iter().filter_map(|row| {
                let mut key = row.qudits;
                key.sort_unstable();
                Some(match self.controls.get(&key)? {
                    CouplingControl::Exchange(control) => json!({
                        "qudits": row.qudits, "kind": "exchange", "unit": control.unit,
                        "amplitudes": control.amplitudes(), "exchange_hz": control.exchange_hz(),
                        "source": control.source(),
                    }),
                    CouplingControl::Table(table) => json!({
                        "qudits": row.qudits, "kind": "table", "amplitudes": table.amplitudes,
                        "values": table.values, "source": table.source,
                    }),
                })
            }).collect());
        }
        if !self.charges.is_empty() {
            fields["interactions"] = Value::Array(
                couplings
                    .iter()
                    .filter_map(|row| {
                        let mut key = row.qudits;
                        key.sort_unstable();
                        Some(json!({
                            "qudits": row.qudits, "kind": "charge",
                            "charge_coupling_hz": self.charges.get(&key)?,
                        }))
                    })
                    .collect(),
            );
        }
    }
}

impl QuantumSystem {
    /// Charge coupling in hertz for a pair, in either carrier order.
    ///
    /// An explicit charge takes precedence over one supplied by measurement.
    pub fn charge_coupling_hz(&self, a: i64, b: i64) -> Option<f64> {
        self.tuning_curves
            .charges
            .get(&[a.min(b), a.max(b)])
            .copied()
            .or_else(|| self.measured_charge_coupling_hz(a, b))
    }

    /// Copy an inline system with a charge coupling on an existing pair.
    ///
    /// Each carrier must give its frequency in hertz and provide a tuning curve.
    /// The pair's idle exchange is still given by [Coupling::strength_hz].
    pub fn with_charge_coupling_hz(
        &self,
        qudits: [i64; 2],
        charge_hz: f64,
    ) -> Result<Self, SystemError> {
        let mut key = qudits;
        key.sort_unstable();
        let path = "charge_coupling_hz";
        if matches!(self.compile_data, CompileData::Registered { .. }) {
            return Err(SystemError::Definition(vec![Problem {
                path: path.into(),
                kind: ProblemKind::Unsupported,
                message: "charge couplings can be set on inline systems".into(),
                value: None,
                fix: None,
            }]));
        }
        let charge = self
            .validate_charge_coupling(key, Some(charge_hz), PythonFloat(charge_hz), path, path)
            .map_err(SystemError::Definition)?;
        let mut system = self.clone();
        system.factory_reference = false;
        system.tuning_curves.charges.insert(key, charge);
        Ok(system)
    }

    pub(super) fn validate_charge_coupling(
        &self,
        key: [i64; 2],
        charge: Option<f64>,
        shown: impl fmt::Display,
        path: &str,
        control_path: &str,
    ) -> Result<f64, Vec<Problem>> {
        let invalid = |path: &str, message: String, fix: Option<String>| Problem {
            path: path.into(),
            kind: ProblemKind::Invalid,
            message,
            value: None,
            fix,
        };
        let [a, b] = key;
        let Some(coupling) = self.coupling(a, b) else {
            return Err(vec![invalid(
                path,
                format!(
                    "names {}, which is not a pair of coupled qudits of the quantum system",
                    PythonTuple(&key),
                ),
                None,
            )]);
        };
        if self.has_pair_control(a, b) {
            return Err(vec![invalid(
                control_path,
                format!(
                    "the coupling of qudits {} is given a control and a charge coupling; a coupling is turned on by its own control or through its qudits' tunings, not both",
                    PythonTuple(&coupling.qudits),
                ),
                None,
            )]);
        }
        if self.has_coupling_operator(a, b) {
            return Err(vec![invalid(
                path,
                "a coupling that states its own operator cannot give a charge coupling".into(),
                None,
            )]);
        }
        let Some(charge) = charge.filter(|hz| hz.is_finite() && *hz > 0.0) else {
            return Err(vec![invalid(
                path,
                format!(
                    "the charge_coupling_hz of the coupling of qudits {}, {shown}, is not a finite coupling above 0 Hz",
                    PythonTuple(&coupling.qudits),
                ),
                None,
            )]);
        };
        let mut problems = Vec::new();
        for id in coupling.qudits {
            let qudit = self.qudit(id).expect("validated coupling");
            if !matches!(qudit.frequency, Frequency::Absolute(_)) {
                problems.push(invalid(
                    path,
                    format!(
                        "is made through its qudits' frequencies in Hz, and qudit {id} gives none (a system whose qudits give offsets or no frequency does not state them)"
                    ),
                    Some("give each qudit its 0-1 frequency in Hz, or the pair a control of its own with control=".into()),
                ));
                break;
            }
            if !self.has_qudit_tuning(id) {
                problems.push(invalid(
                    path,
                    format!("is made through its qudits' tunings, and qudit {id} has none"),
                    Some(format!(
                        "give qudit {id} a tuning: PhysicalQudit(..., tuning=...)"
                    )),
                ));
            }
        }
        if problems.is_empty() {
            Ok(charge)
        } else {
            Err(problems)
        }
    }
}
