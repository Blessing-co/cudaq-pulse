// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use cudaq_pulse_sys as sys;
use serde::Deserialize;

use super::{
    BuildError, BuildResult, Expr, KernelBuilder, Measurement, NumericType, Qudit,
    regions::text_words, word,
};
use crate::{
    Error,
    formatting::PythonString,
    module::{Buffer, check_status},
    packed_schema as packed,
};

/// Ordinary lines of one qudit argument used by a calibration definition.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DefinitionLines {
    /// The definition uses the qudit's drive line and tone.
    pub drive: bool,
    /// The definition uses the qudit's readout line and tone.
    pub readout: bool,
}

/// A definition's resolved signature in argument order.
pub struct Definition<'a> {
    /// Definition symbol published by the compile target.
    pub name: &'a str,
    /// Types of the numeric arguments in declaration order.
    pub value_types: &'a [NumericType],
    /// Line requirements of each qudit argument in declaration order.
    pub qudit_lines: &'a [DefinitionLines],
    /// For each required coupling line, the positions it reaches in the qudit argument list.
    pub coupling_lines: &'a [&'a [usize]],
    /// Number of measurement values returned to the calling kernel.
    pub measurements: usize,
    /// Number of readouts the definition records, including internal readouts.
    pub readouts: usize,
}

/// A named calibration that is resolved against the kernel's current target.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct StoredGate(String);

impl StoredGate {
    /// The key used to resolve the calibration definition.
    pub fn name(&self) -> &str {
        &self.0
    }

    pub(crate) fn find(
        name: &str,
        system: &str,
        definitions: &BTreeMap<String, String>,
    ) -> Result<Self, Error> {
        if !definitions.contains_key(name) {
            return Err(missing_gate(name, system, definitions));
        }
        Ok(Self(name.to_owned()))
    }
}

fn missing_gate(name: &str, system: &str, definitions: &BTreeMap<String, String>) -> Error {
    let known = if definitions.is_empty() {
        "none".to_owned()
    } else {
        definitions
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ")
    };
    Error::NotFound(format!(
        "quantum system {} has no definition {} in its mlir_definitions (its definitions: {known})",
        PythonString(system),
        PythonString(name)
    ))
}

impl fmt::Display for StoredGate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StoredGate({})", PythonString(self.name()))
    }
}

#[derive(Deserialize)]
struct Signature {
    values: Vec<(String, String, u8)>,
    qudits: Vec<(bool, bool)>,
    coupling: Vec<Vec<usize>>,
    readouts: usize,
    returned: Vec<i64>,
    defaults: BTreeMap<String, i64>,
}

fn span(text: &str) -> sys::cqp_load_text {
    sys::cqp_load_text {
        data: text.as_ptr().cast(),
        size: text.len(),
    }
}

fn signature(name: &str, source: &str, lines: &[(bool, bool)]) -> BuildResult<Signature> {
    crate::check_abi()?;
    let input = sys::cqp_load_definition {
        name: span(name),
        module: span(source),
    };
    let lines = lines
        .iter()
        .map(|&(drive, readout)| sys::cqp_load_qudit_lines {
            drive: u8::from(drive),
            readout: u8::from(readout),
        })
        .collect::<Vec<_>>();
    let mut output = sys::cqp_buffer {
        data: std::ptr::null_mut(),
        size: 0,
    };
    // SAFETY: The borrowed definition text and line flags live through the
    // call, and the output points to a writable buffer descriptor.
    check_status(unsafe {
        sys::cqp_calibration_definition_signature(&input, lines.as_ptr(), lines.len(), &mut output)
    })?;
    let buffer = Buffer(output);
    serde_json::from_slice(buffer.bytes()?).map_err(|_| {
        BuildError::Native(Error::InvalidNativeOutput {
            operation: "read calibration definition signature",
            reason: "invalid signature JSON",
        })
    })
}

impl KernelBuilder<'_> {
    /// Whether the recorded kernel calls any calibration definitions.
    #[cfg(test)]
    pub(crate) fn has_definition_calls(&self) -> bool {
        self.has_definition_calls
    }

    /// Call a stored calibration on the supplied qudits, with values by name.
    /// A declared default supplies a length left out of the call.
    #[track_caller]
    pub fn call_gate(
        &mut self,
        gate: &StoredGate,
        qudits: &[Qudit],
        values: &[(&str, Expr)],
    ) -> BuildResult<Vec<Measurement>> {
        self.ready()?;
        let target = self.target.ok_or(BuildError::InvalidInput(
            "a stored calibration gate requires a compile target",
        ))?;
        let name = gate.name();
        let definitions = target.calibration_definitions();
        let source = definitions
            .get(name)
            .ok_or_else(|| missing_gate(name, target.system_name(), definitions))?;
        for qudit in qudits {
            self.check_scope(qudit.owner, qudit.scope)?;
        }
        let carriers = qudits.iter().map(|qudit| qudit.index).collect::<Vec<_>>();
        let lines = if carriers.iter().any(|&carrier| carrier < 0) {
            if target
                .line_availability(target.carrier_ids())
                .iter()
                .any(|&(drive, readout)| !drive || !readout)
            {
                return Err(BuildError::InvalidInput(
                    "a stored calibration with runtime qudits needs drive and readout lines on every carrier",
                ));
            }
            Vec::new()
        } else {
            target.line_availability(&carriers)
        };
        let signature = signature(name, source, &lines)?;
        let mut named = BTreeMap::new();
        for (name, value) in values {
            if named.insert(*name, value.clone()).is_some() {
                return Err(BuildError::InvalidInput(
                    "a calibration argument is given twice",
                ));
            }
        }

        let mut arguments = Vec::with_capacity(signature.values.len());
        let mut types = Vec::with_capacity(signature.values.len());
        for (parameter, dtype, length) in &signature.values {
            types.push(match dtype.as_str() {
                "f64" => NumericType::F64,
                "i64" => NumericType::I64,
                _ => {
                    return Err(BuildError::InvalidInput(
                        "unsupported calibration value type",
                    ));
                }
            });
            let default = signature.defaults.get(parameter).filter(|_| *length != 0);
            let value = named
                .remove(parameter.as_str())
                .or_else(|| default.copied().map(Expr::from));
            arguments.push(value.ok_or(BuildError::InvalidInput(
                "a required calibration value is missing",
            ))?);
        }
        if !named.is_empty() {
            return Err(BuildError::InvalidInput(
                "an unknown calibration value was given",
            ));
        }
        let qudit_lines = signature
            .qudits
            .iter()
            .map(|&(drive, readout)| DefinitionLines { drive, readout })
            .collect::<Vec<_>>();
        let coupling_lines = signature
            .coupling
            .iter()
            .map(Vec::as_slice)
            .collect::<Vec<_>>();
        let definition = Definition {
            name,
            value_types: &types,
            qudit_lines: &qudit_lines,
            coupling_lines: &coupling_lines,
            measurements: signature.returned.len(),
            readouts: signature.readouts,
        };
        self.call(&definition, qudits, &arguments)
    }

    /// Record a named calibration call with its carrier and numeric arguments.
    #[track_caller]
    pub fn call(
        &mut self,
        definition: &Definition<'_>,
        qudits: &[Qudit],
        values: &[Expr],
    ) -> BuildResult<Vec<Measurement>> {
        self.ready()?;
        if definition.name.is_empty() || definition.name.contains('\0') {
            return Err(BuildError::InvalidInput(
                "a calibration definition needs a symbol",
            ));
        }
        if self.target.is_some_and(|target| {
            !target
                .calibration_definitions()
                .contains_key(definition.name)
        }) {
            return Err(BuildError::InvalidInput(
                "the calibration definition is absent from the target",
            ));
        }
        if qudits.len() != definition.qudit_lines.len()
            || values.len() != definition.value_types.len()
        {
            return Err(BuildError::InvalidInput(
                "the arguments do not match the calibration definition",
            ));
        }
        let mut carriers = BTreeSet::new();
        for qudit in qudits {
            self.check_scope(qudit.owner, qudit.scope)?;
            if !carriers.insert(qudit.index) {
                return Err(BuildError::InvalidInput(
                    "a calibration definition needs distinct qudits",
                ));
            }
        }
        if values.iter().any(Expr::contains_runtime_choice) {
            return Err(BuildError::InvalidInput(
                "calibration values must be known before the program runs",
            ));
        }
        for coupling in definition.coupling_lines {
            if coupling.is_empty()
                || coupling.iter().any(|place| *place >= qudits.len())
                || coupling.iter().collect::<BTreeSet<_>>().len() != coupling.len()
            {
                return Err(BuildError::InvalidInput(
                    "a calibration coupling line has invalid qudit positions",
                ));
            }
        }
        let mut arguments = Vec::with_capacity(values.len());
        for (value, &dtype) in values.iter().zip(definition.value_types) {
            arguments.push(self.numeric(value, dtype)?);
        }
        let mut states = Vec::new();
        for (qudit, lines) in qudits.iter().zip(definition.qudit_lines) {
            if lines.drive {
                let line = self.drive_line(qudit)?;
                states.extend([State::Line(line.0.index), State::Tone(line.1.index)]);
            }
            if lines.readout {
                let line = self.readout_line(qudit)?;
                states.extend([State::Line(line.0.index), State::Tone(line.1.index)]);
            }
        }
        for coupling in definition.coupling_lines {
            let reached = coupling
                .iter()
                .map(|&place| qudits[place])
                .collect::<Vec<_>>();
            let line = self.coupling_line(&reached)?;
            states.push(State::Line(line.key.index));
        }

        let result_count = states
            .len()
            .checked_add(definition.measurements)
            .ok_or(BuildError::ValueOverflow)?;
        let start = self.reserve(result_count)?;
        let mut ids = start..start + word(result_count)?;
        let mut payload = vec![
            word(definition.name.len())?,
            word(values.len())?,
            word(states.len())?,
            word(definition.measurements)?,
            word(definition.readouts)?,
        ];
        payload.extend(arguments);
        for (state, result) in states.iter().zip(ids.by_ref()) {
            let input = match *state {
                State::Line(index) => self.lines[index].id,
                State::Tone(index) => self.tones[index].id,
            };
            payload.extend([input, result]);
        }
        payload.extend(ids.clone());
        payload.extend(text_words(definition.name));
        self.op(packed::write_call_definition, &payload, 0)?;
        for (state, result) in states.into_iter().zip(start..) {
            match state {
                State::Line(index) => self.set_line_id(index, result),
                State::Tone(index) => self.set_tone_id(index, result),
            }
        }
        self.has_definition_calls = true;
        Ok(ids.map(|id| Measurement(self.value(id))).collect())
    }
}

enum State {
    Line(usize),
    Tone(usize),
}
