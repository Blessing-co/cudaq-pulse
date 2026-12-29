// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller exports, with typed readers for compact programs and runtime values.

use crate::{Module, Schedule, Target};

pub(crate) mod metadata;
mod waveform;

#[doc(inline)]
pub use cudaq_pulse_codec::export::{
    BoundParameter, CallManifest, ClassicalReportEntry, Condition, ControllerCall, ControllerEvent,
    ControllerLine, ControllerLink, ControllerProgram, EventKind, Expression, ExpressionError,
    ExpressionOp, ExpressionTerm, Format, LineRole, ManifestFunction, ManifestLatency, RuntimeTone,
    Scalar, ScalarKind, Segment, ShapeKey, Tone, UnrollError, Waveform, WaveformSamples,
    evaluate_expression, shape_key, shape_known, unroll,
};
pub use waveform::{WaveformError, sample_waveform, sample_waveform_at};

/// Target facts and sample settings for writing a controller program.
#[derive(Clone, Debug)]
pub struct ExportOptions<'a> {
    /// Label written to the export's `quantum_system` field.
    pub quantum_system: &'a str,
    /// Native drive frequencies indexed by physical carrier.
    pub drive_frequencies_hz: &'a [f64],
    /// Native readout frequencies indexed by physical carrier.
    pub readout_frequencies_hz: &'a [f64],
    /// Optional readout depletion times in ns, indexed by physical carrier.
    pub readout_depletion_ns: &'a [f64],
    /// Target controller and classical link metadata.
    pub target: Option<&'a Target>,
    /// Explicit carrier order. An empty slice uses the carriers of the program's lines.
    pub qudits: &'a [i64],
    /// Explicit converter rate. `None` writes a program without a sample table.
    pub sample_rate_ghz: Option<f64>,
    /// Scheduling policy used to build the module.
    pub schedule: Schedule,
}

impl<'a> ExportOptions<'a> {
    /// Use the target frequencies and depletion settings, ALAP scheduling, and no sample table.
    pub fn new(quantum_system: &'a str, target: &'a Target) -> Self {
        Self {
            quantum_system,
            drive_frequencies_hz: target.qudit_frequencies_hz(),
            readout_frequencies_hz: target.readout_frequencies_hz(),
            readout_depletion_ns: target.readout_depletion_ns(),
            target: Some(target),
            qudits: &[],
            sample_rate_ghz: None,
            schedule: Schedule::Alap,
        }
    }
}

/// One binding of a symbol declared in a symbolic controller program.
#[derive(Clone, Copy, Debug)]
pub enum ExportSymbolValue {
    /// Bind a runtime carrier to the given placement slot.
    Slot(usize),
    /// Bind a scalar floating-point parameter.
    Float(f64),
    /// Bind one element of a floating-point vector parameter.
    VectorElement(f64),
}

/// A symbol declaration and its value in the current specialization.
#[derive(Clone, Copy, Debug)]
pub struct ExportSymbol<'a> {
    /// Symbol name used by the exported program.
    pub name: &'a str,
    /// Name of the source parameter.
    pub parameter: &'a str,
    /// Zero-based element index for a vector parameter.
    pub position: Option<usize>,
    /// Value bound to the symbol in this specialization.
    pub value: ExportSymbolValue,
}

/// Provenance for a concrete /1 export. The original symbolic module
/// supplies dependencies while the role supplies the values that were bound.
#[derive(Clone, Copy, Debug)]
pub struct ExportRole<'a> {
    /// Original module that declares the symbolic dependencies.
    pub symbolic_module: &'a Module,
    /// Identifier of the original symbolic program.
    pub program_id: &'a str,
    /// Physical carrier IDs in placement slot order.
    pub slot_carriers: &'a [i64],
    /// Values bound to the original program's symbols.
    pub symbols: &'a [ExportSymbol<'a>],
}
