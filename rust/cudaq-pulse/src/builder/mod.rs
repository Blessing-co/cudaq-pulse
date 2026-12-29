// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust kernel authoring with explicit host and recorded control flow.
//!
//! Python's `compare_symbolic`, `compare_measurement`, and `bad_attribute`
//! corpus cases name errors caught by Rust's type checker. Kernel parameters
//! are expressions, measurements are runtime conditions, and line handles
//! expose only their supported operations.
//!
//! ```compile_fail
//! use cudaq_pulse::Param;
//! let amplitude = Param::<f64>::new(0, "amplitude");
//! if amplitude.expr() > 0.3 { }
//! ```
//!
//! ```compile_fail
//! use cudaq_pulse::Measurement;
//! fn exceeded(readout: Measurement) -> bool { readout > 1 }
//! ```
//!
//! ```compile_fail
//! use cudaq_pulse::DriveLine;
//! fn missing(line: DriveLine) { let _ = line.missing; }
//! ```
//!
//! The Python tracer refuses the corpus's `while_loop` case. A Rust host
//! `while` loop may emit a fixed number of operations as its body runs.
//! Use a builder region for recorded loops, and use `if_` to branch on a
//! measurement or a classical answer bit.

mod area_intent;
mod chosen;
mod classical;
mod conditions;
mod definitions;
mod gates;
mod motion;
mod numeric;
#[cfg(feature = "macros")]
pub(crate) use numeric::float_array_element_name;
mod pulse;
mod regions;
mod returns;
mod specialization_warnings;
mod unit_warnings;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
    panic::Location as SourceLocation,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::{
    LineRole, Target,
    formatting::PythonString,
    packed_schema as packed,
    units::{RoundDirection, Time, UnitError},
};

pub use chosen::Chosen;
pub use classical::{
    ClassicalAnswer, ClassicalArgument, ClassicalBit, ClassicalCall, ClassicalFunction,
    ClassicalReply, ClassicalType, Comparison, LatencyMode,
};
use conditions::CompoundFact;
pub use conditions::Cond;
pub use definitions::{Definition, DefinitionLines, StoredGate};
use motion::MotionState;
pub use motion::{CouplingLine, CouplingPlacement, CouplingPump, MoveLine, SiteMove};
use numeric::NumericKey;
pub use numeric::{Expr, NumericType, Param, ParameterInfo};
pub use pulse::{AreaEnvelope, AreaLength, AreaSelection, AreaShape};
pub use regions::{BlockPolicy, ExitWhen, LoopExit, StandInCondition};
use regions::{BranchEntry, Location, LoopState};
pub use returns::{
    EnsembleReturn, Expectation, KernelReturn, KernelRunError, ReturnSources, ReturnedSimulation,
    ReturningKernel, ShotRecord,
};
pub use specialization_warnings::SpecializationWarning;
use specialization_warnings::StaticParameterUse;
use unit_warnings::UnitDiagnostics;
pub use unit_warnings::UnitWarning;

const MAX_CYCLES: i64 = 1 << 53;
const INITIAL_PACKED_WORD_CAPACITY: usize = 64;
const BULK_QUDIT_BINDINGS: usize = 8;
static NEXT_BUILDER: AtomicU64 = AtomicU64::new(1);

type Writer = fn(&mut Vec<i64>, &[i64], u16) -> Result<(), packed::RecordError>;
/// Result of recording a Rust kernel operation.
pub type BuildResult<T> = Result<T, BuildError>;

/// Failure while recording a Rust kernel.
#[derive(Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BuildError {
    /// An operation received an invalid argument.
    InvalidInput(&'static str),
    /// The requested named line does not reach the carrier.
    #[doc = include_str!("../python_links/BuildError/UnknownNamedLine.md")]
    UnknownNamedLine(String),
    /// A coupling line's target has no single resolved pump tone.
    CouplingTone(String),
    /// A classical argument has a different element count than its declaration.
    ClassicalArgumentLength {
        /// Name of the compiled function.
        function: String,
        /// One-based argument position.
        argument: usize,
        /// Declared wire type and size.
        expected: ClassicalType,
        /// Supplied element count.
        actual: usize,
    },
    /// A pulse or wait duration cannot be recorded as requested.
    InvalidDuration(&'static str),
    /// A waveform has invalid shape parameters or composition.
    InvalidWaveform(&'static str),
    /// The kernel exceeds a supported recording or target limit.
    LimitExceeded(&'static str),
    /// Recording attempted to write another operation after reaching its budget.
    TraceLimitExceeded {
        /// Maximum number of operations in the recording.
        limit: usize,
        /// Source location of the operation that would exceed the budget.
        location: &'static SourceLocation<'static>,
    },
    /// A requested calibration is unavailable or invalid.
    Calibration(&'static str),
    /// A fixed qudit's system differs from the kernel's compile target.
    #[doc = include_str!("../python_links/BuildError/QuantumSystemMismatch.md")]
    QuantumSystemMismatch {
        /// The qudit's system.
        system: String,
        /// The fixed physical carrier.
        carrier: i64,
        /// The name of the kernel's compile target, when available.
        target_system: Option<String>,
        /// Source location of the handle binding.
        location: &'static SourceLocation<'static>,
    },
    /// A handle belongs to a different kernel recording.
    WrongBuilder,
    /// A recorded value is used outside its defining region.
    OutOfScope,
    /// A value exceeds the range of a packed word.
    ValueOverflow,
    /// The program still has an open region or an unresolved placeholder.
    UnfinishedRegion,
    /// An earlier failure left the recording incomplete.
    Aborted,
    /// A check of a host value failed while recording a kernel.
    AssertionFailed {
        /// Detail supplied by the kernel, possibly empty.
        message: String,
        /// Source location of the check.
        location: &'static SourceLocation<'static>,
    },
    /// The packed operation could not be encoded.
    Encoding(packed::RecordError),
    /// A time value could not be converted to program units.
    Units(UnitError),
    /// The native library reported a failure.
    Native(crate::Error),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(reason)
            | Self::InvalidDuration(reason)
            | Self::InvalidWaveform(reason)
            | Self::LimitExceeded(reason)
            | Self::Calibration(reason) => f.write_str(reason),
            Self::TraceLimitExceeded { limit, .. } => write!(
                f,
                "the kernel traces more than {limit} operations. Increase max_traced_operations on #[kernel]"
            ),
            Self::UnknownNamedLine(diagnostic) | Self::CouplingTone(diagnostic) => {
                f.write_str(diagnostic)
            }
            Self::ClassicalArgumentLength {
                function,
                argument,
                expected,
                actual,
            } => write!(
                f,
                "{function} argument {argument} takes {} {} ({}), got {actual}",
                expected.count(),
                expected.element_name(),
                expected.descriptor(),
            ),
            Self::QuantumSystemMismatch {
                system,
                carrier,
                target_system,
                ..
            } => {
                write!(
                    f,
                    "bound_qudit(): qudit {carrier} of {system} differs from the kernel's compile target"
                )?;
                if let Some(name) = target_system {
                    write!(f, " {}", PythonString(name))?;
                }
                f.write_str(": take the handle from the quantum system the kernel was compiled for")
            }
            Self::WrongBuilder => f.write_str("this value comes from another kernel builder"),
            Self::OutOfScope => f.write_str("this value is outside its kernel region"),
            Self::ValueOverflow => f.write_str("a packed value exceeds the native word size"),
            Self::UnfinishedRegion => f.write_str("the packed program has an unfinished region"),
            Self::Aborted => f.write_str("the kernel builder stopped after an incomplete record"),
            Self::AssertionFailed { message, .. } if message.is_empty() => {
                f.write_str("assertion failed in kernel")
            }
            Self::AssertionFailed { message, .. } => {
                write!(f, "assertion failed in kernel: {message}")
            }
            Self::Encoding(error) => write!(f, "cannot encode a packed record ({error:?})"),
            Self::Units(error) => fmt::Display::fmt(error, f),
            Self::Native(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for BuildError {}

impl BuildError {
    /// Source location of an assertion, incompatible handle binding, or exceeded trace budget.
    pub const fn location(&self) -> Option<&'static SourceLocation<'static>> {
        match self {
            Self::AssertionFailed { location, .. }
            | Self::QuantumSystemMismatch { location, .. }
            | Self::TraceLimitExceeded { location, .. } => Some(*location),
            _ => None,
        }
    }

    /// Return the stable diagnostic code, when one was assigned.
    pub fn error_code(&self) -> Option<crate::ErrorCode> {
        match self {
            Self::InvalidDuration(_) => Some(crate::ErrorCode::InvalidDuration),
            Self::InvalidWaveform(_) => Some(crate::ErrorCode::InvalidWaveform),
            Self::UnknownNamedLine(_) => Some(crate::ErrorCode::ControlSystem),
            Self::LimitExceeded(_) | Self::TraceLimitExceeded { .. } => {
                Some(crate::ErrorCode::LimitExceeded)
            }
            Self::Calibration(_) => Some(crate::ErrorCode::Calibration),
            Self::AssertionFailed { .. } => Some(crate::ErrorCode::KernelRaised),
            Self::Native(error) => error.error_code(),
            _ => None,
        }
    }
}

impl From<UnitError> for BuildError {
    fn from(error: UnitError) -> Self {
        Self::Units(error)
    }
}

impl From<crate::Error> for BuildError {
    fn from(error: crate::Error) -> Self {
        Self::Native(error)
    }
}

/// Carrier handle scoped to the kernel that records it.
#[derive(Clone, Copy, Debug)]
pub struct Qudit {
    owner: u64,
    index: i64,
    scope: usize,
}

/// Frequency and phase frame handle for pulse operations.
#[derive(Clone, Copy, Debug)]
pub struct Tone {
    owner: u64,
    index: usize,
}

#[derive(Clone, Copy, Debug)]
struct LineKey {
    owner: u64,
    index: usize,
}

/// Drive line and its default tone in a kernel.
#[derive(Debug)]
pub struct DriveLine(LineKey, Tone);

impl DriveLine {
    /// Return this line's default tone.
    pub fn tone(&self) -> Tone {
        self.1
    }
}

/// Readout line and its default tone in a kernel.
#[derive(Debug)]
pub struct ReadoutLine(LineKey, Tone);

impl ReadoutLine {
    /// Return this line's default tone.
    pub fn tone(&self) -> Tone {
        self.1
    }
}

/// Mutable borrow of a line for an operation that accepts multiple line roles.
pub enum Line<'a> {
    /// Carrier drive line.
    Drive(&'a mut DriveLine),
    /// Carrier readout line.
    Readout(&'a mut ReadoutLine),
    /// Line for a carrier coupling.
    Coupling(&'a mut CouplingLine),
    /// Neutral-atom move line.
    Move(&'a mut MoveLine),
}

impl Line<'_> {
    fn key(&self) -> LineKey {
        match self {
            Self::Drive(line) => line.0,
            Self::Readout(line) => line.0,
            Self::Coupling(line) => line.key,
            Self::Move(line) => line.0,
        }
    }
}

impl<'a> From<&'a mut DriveLine> for Line<'a> {
    fn from(line: &'a mut DriveLine) -> Self {
        Self::Drive(line)
    }
}

impl<'a> From<&'a mut ReadoutLine> for Line<'a> {
    fn from(line: &'a mut ReadoutLine) -> Self {
        Self::Readout(line)
    }
}

#[derive(Clone, Copy, Debug)]
struct Value {
    owner: u64,
    id: i64,
    scope: usize,
}

/// Recorded waveform with a fixed or runtime-computed duration.
#[derive(Clone, Copy, Debug)]
pub struct Waveform {
    value: Value,
    duration: Option<i64>,
    has_imaginary: bool,
}

impl Waveform {
    /// Return the duration in program cycles when it is fixed.
    pub fn duration_cycles(&self) -> Option<i64> {
        self.duration
    }
}

/// Handle to the measured level returned by a readout.
#[derive(Clone, Copy, Debug)]
pub struct Measurement(Value);

/// A measured outcome or an encoded runtime boolean used by a branch or select.
#[derive(Clone, Copy, Debug)]
pub struct Condition {
    value: Value,
    kind: ConditionKind,
    stand_in: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ConditionKind {
    Measurement,
    Bit,
}

impl Condition {
    fn new(value: Value, kind: ConditionKind) -> Self {
        Self {
            value,
            kind,
            stand_in: false,
        }
    }
}

impl From<Measurement> for Condition {
    fn from(value: Measurement) -> Self {
        Self::new(value.0, ConditionKind::Measurement)
    }
}

/// Handle to the signal returned by a probe.
#[derive(Clone, Copy, Debug)]
pub struct Probe(Value);

#[derive(Clone, Copy)]
struct LineState {
    id: i64,
    kind: LineKind,
    tone: Option<usize>,
    scope: usize,
    custom_line: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LineKind {
    Qudit(i64, LineRole, i64),
    Coupling(CouplingPlacement, usize),
    Move(i64),
}

impl LineKind {
    fn sync_code(self) -> i64 {
        match self {
            Self::Qudit(_, LineRole::Drive, _) | Self::Move(_) => packed::LINE_TYPE_DRIVE_LINE,
            Self::Qudit(_, LineRole::Readout, _) => packed::LINE_TYPE_READOUT_LINE,
            Self::Coupling(..) => 2,
        }
    }
}

#[derive(Clone, Copy)]
struct ToneState {
    id: i64,
    scope: usize,
    origin: ToneOrigin,
}

#[derive(Clone, Copy)]
enum ToneOrigin {
    Explicit,
    DriveLine(usize),
    DriveTransition(i64, [i64; 2]),
    Readout,
    Coupling(CouplingPump),
}

struct CycleLimit {
    max_cycles: i64,
    position: usize,
}

/// Duration of a pulse or wait in program cycles, physical time, or a runtime expression.
#[derive(Clone, Debug)]
pub enum Duration {
    /// Fixed integer count of program cycles.
    Cycles(i64),
    /// Physical time converted using the program clock.
    Time(Time),
    /// Recorded expression evaluated to a count of program cycles.
    Expression(Expr),
}

impl From<i64> for Duration {
    fn from(cycles: i64) -> Self {
        Self::Cycles(cycles)
    }
}

impl From<Time> for Duration {
    fn from(time: Time) -> Self {
        Self::Time(time)
    }
}

impl From<Expr> for Duration {
    fn from(expression: Expr) -> Self {
        Self::Expression(expression)
    }
}

/// Time-valued shape parameter such as a waveform width or rise time.
#[derive(Clone, Debug)]
pub enum ShapeTime {
    /// Fixed or symbolic value in program cycles.
    Cycles(Expr),
    /// Physical time converted using the program clock.
    Time(Time),
}

impl<T: Into<Expr>> From<T> for ShapeTime {
    fn from(cycles: T) -> Self {
        Self::Cycles(cycles.into())
    }
}

impl From<Time> for ShapeTime {
    fn from(time: Time) -> Self {
        Self::Time(time)
    }
}

#[derive(Default)]
struct RecordingDiagnostics {
    unit: Option<UnitDiagnostics>,
    static_parameter_uses: Vec<StaticParameterUse>,
    area_intents: BTreeMap<i64, area_intent::AreaIntent>,
}

/// Recording state shared by the kernel macro and internal parity tests.
pub struct KernelBuilder<'a> {
    owner: u64,
    target: Option<&'a Target>,
    clock_ghz: f64,
    words: Vec<i64>,
    sources: Vec<(usize, &'static SourceLocation<'static>)>,
    timing_break_sites: BTreeMap<(&'static str, u32), usize>,
    diagnostics: Option<Box<RecordingDiagnostics>>,
    last_opcode: Option<i64>,
    next_id: i64,
    qudit_count: i64,
    op_count: usize,
    pub(crate) max_traced_operations: usize,
    #[cfg(feature = "macros")]
    pub(crate) unroll_threshold: usize,
    expectation_count: usize,
    has_definition_calls: bool,
    has_rolled_classical_calls: bool,
    uses_float_duration: bool,
    uses_float_sigma: bool,
    qudits: BTreeMap<(usize, i64), Qudit>,
    compact_root_qudits: u64,
    lines: Vec<LineState>,
    highest_line_carrier: i64,
    broadcast_drive_lines: BTreeMap<(Vec<i64>, i64), f64>,
    coupling_lines: BTreeMap<Vec<i64>, Vec<usize>>,
    motion: MotionState,
    tones: Vec<ToneState>,
    carried_names: BTreeMap<Location, String>,
    classical_functions: Vec<ClassicalFunction>,
    stand_ins: BTreeSet<i64>,
    branch_facts: BTreeMap<i64, bool>,
    branch_entries: Vec<BranchEntry>,
    compound_facts: Vec<CompoundFact>,
    parameters: BTreeMap<usize, (ParameterInfo, i64)>,
    numeric_values: HashMap<NumericKey, (Expr, i64)>,
    numeric_order: Vec<NumericKey>,
    scopes: Vec<usize>,
    loops: Vec<LoopState>,
    next_scope: usize,
    cycle_limit: Option<CycleLimit>,
    aborted: bool,
}

#[cfg(test)]
impl KernelBuilder<'static> {
    /// Start a recording with the given positive clock frequency in GHz.
    pub(crate) fn new(clock_ghz: f64) -> BuildResult<Self> {
        Self::with_clock(clock_ghz, None)
    }
}

impl<'a> KernelBuilder<'a> {
    /// Start a recording using the target's clock and physical line metadata.
    pub(crate) fn for_target(target: &'a Target) -> Self {
        Self::with_clock(target.clock_ghz(), Some(target)).expect("validated target clock")
    }

    fn with_clock(clock_ghz: f64, target: Option<&'a Target>) -> BuildResult<Self> {
        if !clock_ghz.is_finite() || clock_ghz <= 0.0 {
            return Err(UnitError::InvalidClock.into());
        }
        let owner = NEXT_BUILDER.fetch_add(1, Ordering::Relaxed);
        assert_ne!(owner, 0, "kernel builder identity space exhausted");
        Ok(Self {
            owner,
            target,
            clock_ghz,
            words: Vec::new(),
            sources: Vec::new(),
            timing_break_sites: BTreeMap::new(),
            diagnostics: None,
            last_opcode: None,
            next_id: 0,
            qudit_count: 0,
            op_count: 0,
            max_traced_operations: 100_000_000,
            #[cfg(feature = "macros")]
            unroll_threshold: 8,
            expectation_count: 0,
            has_definition_calls: false,
            has_rolled_classical_calls: false,
            uses_float_duration: false,
            uses_float_sigma: false,
            qudits: BTreeMap::new(),
            compact_root_qudits: 0,
            lines: Vec::new(),
            highest_line_carrier: i64::MIN,
            broadcast_drive_lines: BTreeMap::new(),
            coupling_lines: BTreeMap::new(),
            motion: MotionState::default(),
            tones: Vec::new(),
            carried_names: BTreeMap::new(),
            classical_functions: Vec::new(),
            stand_ins: BTreeSet::new(),
            branch_facts: BTreeMap::new(),
            branch_entries: Vec::new(),
            compound_facts: Vec::new(),
            parameters: BTreeMap::new(),
            numeric_values: HashMap::new(),
            numeric_order: Vec::new(),
            scopes: vec![0],
            loops: Vec::new(),
            next_scope: 1,
            cycle_limit: None,
            aborted: false,
        })
    }

    /// Return the carrier count implied by the bound physical IDs.
    #[cfg(test)]
    pub(crate) fn qudit_count(&self) -> i64 {
        self.qudit_count
    }

    /// Return the number of operations recorded so far.
    #[cfg(test)]
    pub(crate) fn op_count(&self) -> usize {
        self.op_count
    }

    /// Assert a build-time condition while recording a kernel.
    ///
    /// Use an empty message for a bare assertion. Runtime conditions are
    /// recorded with [`Self::if_cond`].
    #[cfg(any(test, feature = "macros"))]
    #[track_caller]
    pub(crate) fn check(&self, condition: bool, message: impl Into<String>) -> BuildResult<()> {
        self.ready()?;
        if condition {
            return Ok(());
        }
        Err(BuildError::AssertionFailed {
            message: message.into(),
            location: SourceLocation::caller(),
        })
    }

    /// Borrow the completed recording as a packed word stream.
    pub(crate) fn words(&self) -> BuildResult<&[i64]> {
        self.ready()?;
        if self.scopes.len() != 1 || !self.stand_ins.is_empty() {
            return Err(BuildError::UnfinishedRegion);
        }
        Ok(&self.words)
    }

    /// Record a target's longest supported program duration. A later limit
    /// tightens the same record, and each line acquired counts toward it.
    #[track_caller]
    pub fn limit_cycles(&mut self, max_cycles: i64) -> BuildResult<()> {
        self.ready()?;
        if max_cycles <= 0 {
            return Err(BuildError::InvalidInput(
                "maximum program duration must be positive",
            ));
        }
        if let Some(limit) = &mut self.cycle_limit {
            limit.max_cycles = limit.max_cycles.min(max_cycles);
        } else {
            let position = self.words.len() + 1;
            self.emit(packed::write_max_cycles, &[max_cycles], 0)?;
            self.cycle_limit = Some(CycleLimit {
                max_cycles,
                position,
            });
        }
        self.update_cycle_limit();
        Ok(())
    }

    #[track_caller]
    fn update_cycle_limit(&mut self) {
        if let Some(limit) = &self.cycle_limit {
            let carriers = self
                .lines
                .iter()
                .map(|line| match line.kind {
                    LineKind::Qudit(..) => 1,
                    LineKind::Coupling(_, carriers) => carriers,
                    LineKind::Move(_) => 0,
                })
                .sum::<usize>();
            self.words[limit.position] =
                (i128::from(limit.max_cycles) * carriers.max(1) as i128).min(1 << 60) as i64;
        }
    }

    /// Bind a physical qudit. Bind input qudits in argument order before
    /// beginning the kernel body, as the Python tracer does.
    #[track_caller]
    pub fn qudit(&mut self, index: i64) -> BuildResult<Qudit> {
        let position = self
            .target
            .map(|target| target.carrier_ids().binary_search(&index));
        if index < 0 || matches!(position, Some(Err(_))) {
            return Err(BuildError::InvalidInput(
                "qudit index is not a physical carrier",
            ));
        }
        self.bind_qudit(index, position.and_then(Result::ok))
    }

    /// Bind a captured or passed qudit after checking its system's target.
    #[track_caller]
    pub fn bound_qudit(&mut self, qudit: crate::system::QuditHandle<'_>) -> BuildResult<Qudit> {
        let target = self.target.ok_or(BuildError::InvalidInput(
            "binding a quantum-system handle needs a compile target",
        ))?;
        let owner = qudit.system().target().map_err(|_| {
            BuildError::Calibration("the qudit's quantum system could not supply a compile target")
        })?;
        if !target.same_recording_document(&owner) {
            let target_name = target.system_name();
            return Err(BuildError::QuantumSystemMismatch {
                system: qudit.system().name().into(),
                carrier: qudit.carrier(),
                target_system: (!target_name.is_empty()).then(|| target_name.to_owned()),
                location: SourceLocation::caller(),
            });
        }
        self.qudit(qudit.carrier())
    }

    /// Bind a runtime qudit slot. Its packed carrier is `-1 - slot`.
    #[track_caller]
    pub fn runtime_qudit(&mut self, slot: i64) -> BuildResult<Qudit> {
        if slot < 0 {
            return Err(BuildError::InvalidInput("runtime slot cannot be negative"));
        }
        self.bind_qudit(-slot.checked_add(1).ok_or(BuildError::ValueOverflow)?, None)
    }

    #[track_caller]
    fn bind_qudit(&mut self, index: i64, position: Option<usize>) -> BuildResult<Qudit> {
        self.ready()?;
        for scope in self.scopes.iter().rev() {
            if let Some(qudit) = self.qudits.get(&(*scope, index)) {
                return Ok(*qudit);
            }
        }
        if self.compact_root_qudits != 0
            && let Some(position) = position
            && self.compact_root_qudits & (1_u64 << position) != 0
        {
            return Ok(Qudit {
                owner: self.owner,
                index,
                scope: 0,
            });
        }
        let count = index.checked_add(1).ok_or(BuildError::ValueOverflow)?;
        self.reserve(1)?; // Qudit binding consumes a value ID without a record.
        self.qudit_count = self.qudit_count.max(count);
        let scope = self.scope();
        let qudit = Qudit {
            owner: self.owner,
            index,
            scope,
        };
        if scope == 0
            && let Some(position) = position
        {
            if self.compact_root_qudits == 0 && self.qudits.len() >= BULK_QUDIT_BINDINGS {
                self.compact_root_bindings();
            }
            if self.compact_root_qudits != 0 {
                self.compact_root_qudits |= 1_u64 << position;
                return Ok(qudit);
            }
        }
        self.qudits.insert((scope, index), qudit);
        Ok(qudit)
    }

    #[cold]
    fn compact_root_bindings(&mut self) {
        let Some(target) = self.target else { return };
        let carriers = target.carrier_ids();
        if carriers.len() > u64::BITS as usize {
            return;
        }
        // Bound carriers use their position in the sorted target inventory, so
        // sparse physical IDs also fit. Nested and runtime bindings keep their
        // existing scope keys.
        let bits = self
            .qudits
            .range((0, 0)..=(0, i64::MAX))
            .fold(0, |bits, (&(_, carrier), _)| {
                let position = carriers.binary_search(&carrier).expect("bound carrier");
                bits | (1_u64 << position)
            });
        if (bits.count_ones() as usize) >= BULK_QUDIT_BINDINGS {
            self.qudits
                .retain(|&(scope, carrier), _| scope != 0 || carrier < 0);
            self.compact_root_qudits = bits;
        }
    }

    fn physical_qudits(&self) -> impl Iterator<Item = i64> + '_ {
        let compact = self
            .target
            .filter(|_| self.compact_root_qudits != 0)
            .map_or(&[][..], Target::carrier_ids);
        compact
            .iter()
            .enumerate()
            .filter_map(|(position, &carrier)| {
                (self.compact_root_qudits & (1_u64 << position) != 0).then_some(carrier)
            })
            .chain(
                self.qudits
                    .keys()
                    .filter_map(|&(_, carrier)| (carrier >= 0).then_some(carrier)),
            )
    }

    /// Acquire the default drive line for a carrier.
    #[track_caller]
    pub fn drive_line(&mut self, qudit: &Qudit) -> BuildResult<DriveLine> {
        let (key, tone) = self.allocate_line(qudit, LineRole::Drive, None)?;
        Ok(DriveLine(key, tone))
    }

    /// Acquire the named drive line that reaches this carrier.
    #[track_caller]
    pub fn drive_line_named(&mut self, qudit: &Qudit, name: &str) -> BuildResult<DriveLine> {
        self.check_scope(qudit.owner, qudit.scope)?;
        let missing = "the target does not publish a supported named drive line for this carrier";
        let target = self.target.ok_or(BuildError::InvalidInput(missing))?;
        if let Some(line) = target.named_drive_line(qudit.index, name) {
            let (key, tone) = self.allocate_line(qudit, LineRole::Drive, Some(line))?;
            return Ok(DriveLine(key, tone));
        }
        if let Some((members, placement, frequency_hz)) = target.named_broadcast_drive_line(name) {
            if members.binary_search(&qudit.index).is_err() {
                return Err(BuildError::InvalidInput(
                    "the named broadcast drive line does not reach this carrier",
                ));
            }
            return self.record_broadcast_drive_line(members, placement, frequency_hz);
        }
        Err(target
            .missing_named_line(qudit.index, LineRole::Drive, name)
            .map_or(
                BuildError::InvalidInput(missing),
                BuildError::UnknownNamedLine,
            ))
    }

    /// Acquire the named drive line's carrier handles in their declared order.
    /// A broadcast line supplies one handle for the entire group.
    #[track_caller]
    pub fn drive_lines_named(&mut self, name: &str) -> BuildResult<Vec<DriveLine>> {
        let target = self.target.ok_or(BuildError::InvalidInput(
            "the target does not publish any named drive lines",
        ))?;
        if let Some((members, placement, frequency_hz)) = target.named_broadcast_drive_line(name) {
            return self
                .record_broadcast_drive_line(members, placement, frequency_hz)
                .map(|line| vec![line]);
        }
        let members = target
            .named_drive_members(name)
            .map_err(BuildError::InvalidInput)?;
        members
            .into_iter()
            .map(|(carrier, placement)| {
                let qudit = self.qudit(carrier)?;
                self.allocate_line(&qudit, LineRole::Drive, Some(placement))
                    .map(|(key, tone)| DriveLine(key, tone))
            })
            .collect()
    }

    /// Acquire the default readout line for a carrier.
    #[track_caller]
    pub fn readout_line(&mut self, qudit: &Qudit) -> BuildResult<ReadoutLine> {
        self.check_scope(qudit.owner, qudit.scope)?;
        let specification = self
            .target
            .map_or(Ok(None), |target| {
                target.readout_line_specification(qudit.index, None)
            })
            .map_err(BuildError::InvalidInput)?;
        let (key, tone) = self.allocate_line(qudit, LineRole::Readout, specification)?;
        Ok(ReadoutLine(key, tone))
    }

    /// Acquire the named readout line that reaches a carrier.
    #[track_caller]
    pub fn readout_line_named(&mut self, qudit: &Qudit, name: &str) -> BuildResult<ReadoutLine> {
        self.check_scope(qudit.owner, qudit.scope)?;
        let specification = self
            .target
            .map_or(Ok(None), |target| {
                target.readout_line_specification(qudit.index, Some(name))
            })
            .map_err(BuildError::InvalidInput)?
            .ok_or_else(|| {
                self.target
                    .and_then(|target| {
                        target.missing_named_line(qudit.index, LineRole::Readout, name)
                    })
                    .map_or(
                        BuildError::InvalidInput(
                            "the target does not publish this named readout line for this carrier",
                        ),
                        BuildError::UnknownNamedLine,
                    )
            })?;
        let (key, tone) = self.allocate_line(qudit, LineRole::Readout, Some(specification))?;
        Ok(ReadoutLine(key, tone))
    }

    /// Acquire each carrier's readout handle on the named line, in its declared order.
    #[track_caller]
    pub fn readout_lines_named(&mut self, name: &str) -> BuildResult<Vec<ReadoutLine>> {
        let target = self.target.ok_or(BuildError::InvalidInput(
            "the target does not publish any named readout lines",
        ))?;
        let members = target
            .readout_line_members(name)
            .map_err(BuildError::InvalidInput)?;
        members
            .into_iter()
            .map(|(carrier, specification)| {
                let qudit = self.qudit(carrier)?;
                self.allocate_line(&qudit, LineRole::Readout, Some(specification))
                    .map(|(key, tone)| ReadoutLine(key, tone))
            })
            .collect()
    }

    #[track_caller]
    fn allocate_line(
        &mut self,
        qudit: &Qudit,
        role: LineRole,
        specification: Option<crate::target::LineSpecification>,
    ) -> BuildResult<(LineKey, Tone)> {
        self.check_scope(qudit.owner, qudit.scope)?;
        let number = specification.map_or(0, |line| line.number);
        let specification = specification.filter(|line| {
            line.number != 0
                || line.frequency_hz.is_some()
                || line.amplitude_scale_rad_per_ns.is_some()
                || line.transition.is_some()
        });
        let custom_line = specification.is_some();
        let kind = LineKind::Qudit(qudit.index, role, number);
        // A carrier above this bound has never allocated a qudit line.
        if qudit.index <= self.highest_line_carrier
            && let Some((index, line)) = self
                .lines
                .iter()
                .enumerate()
                .find(|(_, line)| line.kind == kind && self.scopes.contains(&line.scope))
        {
            if line.custom_line != custom_line {
                return Err(BuildError::InvalidInput(match role {
                    LineRole::Drive => "acquire this drive line consistently by name",
                    LineRole::Readout => "acquire this readout line consistently by name",
                }));
            }
            let key = LineKey {
                owner: self.owner,
                index,
            };
            let tone = Tone {
                owner: self.owner,
                index: line.tone.expect("qudit line tone"),
            };
            return Ok((key, tone));
        }
        let line = self.reserve(2)?;
        let tone = Tone {
            owner: self.owner,
            index: self.tones.len(),
        };
        let key = LineKey {
            owner: self.owner,
            index: self.lines.len(),
        };
        let write = match role {
            LineRole::Drive => packed::write_alloc_drive,
            LineRole::Readout => packed::write_alloc_readout,
        };
        if let Some(specification) = specification {
            let transition = specification
                .transition
                .map_or(-1, |[lower, upper]| (lower << 16) | upper);
            self.op(
                write,
                &[
                    qudit.index,
                    line,
                    line + 1,
                    number,
                    bits(specification.frequency_hz.unwrap_or(f64::NAN)),
                    bits(specification.amplitude_scale_rad_per_ns.unwrap_or(f64::NAN)),
                    transition,
                ],
                0,
            )?;
        } else {
            self.op(write, &[qudit.index, line, line + 1], 0)?;
        }
        let scope = self.scope();
        if scope == 0 && key.index >= 8 && key.index == self.lines.capacity() {
            self.reserve_bound_lines(key.index);
        }
        self.lines.push(LineState {
            id: line,
            kind,
            tone: Some(tone.index),
            scope,
            custom_line,
        });
        self.highest_line_carrier = self.highest_line_carrier.max(qudit.index);
        self.tones.push(ToneState {
            id: line + 1,
            scope,
            origin: match role {
                LineRole::Drive => ToneOrigin::DriveLine(key.index),
                LineRole::Readout => ToneOrigin::Readout,
            },
        });
        self.update_cycle_limit();
        Ok((key, tone))
    }

    #[cold]
    fn reserve_bound_lines(&mut self, acquired: usize) {
        // Each already bound physical qudit may acquire a line and its tone.
        // Follow the usual geometric growth while skipping intermediate
        // allocations. Limit the hint by how many lines are already in use.
        let bound = if self.compact_root_qudits == 0 {
            self.qudits.range((0, 0)..=(0, i64::MAX)).count()
        } else {
            self.compact_root_qudits.count_ones() as usize
        };
        let capacity = bound
            .checked_next_power_of_two()
            .unwrap_or(bound)
            .min(acquired.saturating_mul(8));
        if capacity > acquired.saturating_mul(2) {
            self.lines.reserve(capacity - acquired);
            self.tones
                .reserve(capacity.saturating_sub(self.tones.len()));
            // The current allocation is already recorded. Reserve source
            // rows for the remaining allocations and a first use of each
            // line. Each allocation contributes at most eight packed words.
            let remaining = capacity - acquired - 1;
            self.sources.reserve(remaining.saturating_add(capacity));
            self.words.reserve(remaining.saturating_mul(8));
        }
    }

    /// Allocate a separate, explicitly configured tone state.
    #[track_caller]
    pub fn tone(&mut self, frequency_hz: f64, phase_rad: f64) -> BuildResult<Tone> {
        self.new_tone(frequency_hz, phase_rad, None, ToneOrigin::Explicit)
    }

    /// Allocate a tone at a target's carrier for the given transition.
    #[track_caller]
    pub fn transition_tone(
        &mut self,
        qudit: &Qudit,
        role: LineRole,
        transition: [i64; 2],
    ) -> BuildResult<Tone> {
        self.check_scope(qudit.owner, qudit.scope)?;
        let missing = || BuildError::InvalidInput("target does not publish the transition tone");
        let target = self.target.ok_or_else(missing)?;
        let frequency = target
            .line_tones(qudit.index, role)
            .and_then(|tones| tones.frequencies_hz.get(&transition))
            .copied()
            .ok_or_else(missing)?;
        // The transition tag selects a carrier. A tone with a resolved frequency needs no tag.
        self.new_tone(
            frequency,
            0.0,
            target.has_own_carrier().then_some(transition),
            match role {
                LineRole::Drive => ToneOrigin::DriveTransition(qudit.index, transition),
                LineRole::Readout => ToneOrigin::Readout,
            },
        )
    }

    #[track_caller]
    fn new_tone(
        &mut self,
        frequency: f64,
        phase: f64,
        transition: Option<[i64; 2]>,
        origin: ToneOrigin,
    ) -> BuildResult<Tone> {
        let frequency = float_bits(frequency)?;
        let phase = float_bits(phase)?;
        let id = self.reserve(1)?;
        if let Some([low, high]) = transition {
            self.op(
                packed::write_alloc_tone,
                &[id, frequency, phase, low, high],
                0,
            )?;
        } else {
            self.op(packed::write_alloc_tone, &[id, frequency, phase], 0)?;
        }
        let tone = Tone {
            owner: self.owner,
            index: self.tones.len(),
        };
        self.tones.push(ToneState {
            id,
            scope: self.scope(),
            origin,
        });
        Ok(tone)
    }

    /// Round a fixed duration to the line's placement grid and return program cycles.
    pub fn round_duration(
        &self,
        line: Line<'_>,
        duration: impl Into<Duration>,
        direction: RoundDirection,
    ) -> BuildResult<i64> {
        let state = self.line_state(line.key())?;
        let grid = match state.kind {
            LineKind::Qudit(qudit, role, _) => self
                .target
                .and_then(|target| target.line_grid(qudit, role))
                .map_or(1, |grid| grid.grid_cycles),
            LineKind::Coupling(placement, _) => placement.grid_cycles.max(1),
            LineKind::Move(_) => 1,
        };
        let cycles = match duration.into() {
            Duration::Cycles(value) => crate::units::round_on_grid(value as f64, grid, direction)?,
            Duration::Time(value) => value.round_cycles(self.clock_ghz, grid, direction)?,
            Duration::Expression(_) => {
                return Err(BuildError::InvalidInput(
                    "a rounded duration must be known when building the kernel",
                ));
            }
        };
        if let Some(checks) = self
            .diagnostics
            .as_ref()
            .and_then(|state| state.unit.as_ref())
        {
            checks.remember_rounded(cycles);
        }
        Ok(cycles)
    }

    fn duration(&self, value: Duration, minimum: i64) -> BuildResult<Duration> {
        let value = match value {
            Duration::Time(time) => time.to_cycles(self.clock_ghz)?,
            Duration::Cycles(cycles) => cycles,
            symbolic => return Ok(symbolic),
        };
        if !(minimum..=MAX_CYCLES).contains(&value) {
            return Err(BuildError::InvalidDuration(
                "duration is outside the supported cycle range",
            ));
        }
        Ok(Duration::Cycles(value))
    }

    fn line_state(&self, key: LineKey) -> BuildResult<LineState> {
        if key.owner != self.owner {
            return Err(BuildError::WrongBuilder);
        }
        let state = self.lines[key.index];
        self.check_scope(key.owner, state.scope)?;
        Ok(state)
    }

    fn tone_id(&self, tone: Tone) -> BuildResult<i64> {
        if tone.owner != self.owner {
            return Err(BuildError::WrongBuilder);
        }
        let state = self.tones[tone.index];
        self.check_scope(tone.owner, state.scope)?;
        Ok(state.id)
    }

    fn value_id(&self, value: Value) -> BuildResult<i64> {
        self.check_scope(value.owner, value.scope)?;
        Ok(value.id)
    }

    fn condition_id(&self, condition: Condition) -> BuildResult<i64> {
        let id = self.value_id(condition.value)?;
        if condition.stand_in && !self.stand_ins.contains(&id) {
            return Err(BuildError::OutOfScope);
        }
        Ok(id)
    }

    fn value(&self, id: i64) -> Value {
        Value {
            owner: self.owner,
            id,
            scope: self.scope(),
        }
    }

    fn scope(&self) -> usize {
        *self.scopes.last().expect("root scope")
    }

    fn check_scope(&self, owner: u64, scope: usize) -> BuildResult<()> {
        self.ready()?;
        if owner != self.owner {
            return Err(BuildError::WrongBuilder);
        }
        if !self.scopes.contains(&scope) {
            return Err(BuildError::OutOfScope);
        }
        Ok(())
    }

    fn ready(&self) -> BuildResult<()> {
        if self.aborted {
            return Err(BuildError::Aborted);
        }
        Ok(())
    }

    #[track_caller]
    fn reserve(&mut self, count: usize) -> BuildResult<i64> {
        self.ready()?;
        let first = self.next_id;
        let Some(next_id) = first.checked_add(word(count)?) else {
            return Err(BuildError::ValueOverflow);
        };
        self.next_id = next_id;
        Ok(first)
    }

    #[track_caller]
    fn emit(&mut self, write: Writer, payload: &[i64], mask: u16) -> BuildResult<()> {
        self.ready()?;
        let start = self.words.len();
        if start == 0 {
            self.words.reserve(INITIAL_PACKED_WORD_CAPACITY);
        }
        let result = write(&mut self.words, payload, mask).map_err(BuildError::Encoding);
        if result.is_err() {
            self.aborted = true;
        } else {
            self.last_opcode = Some(self.words[start] & packed::OPCODE_MASK);
            self.sources.push((start, SourceLocation::caller()));
        }
        result
    }

    #[track_caller]
    fn op(&mut self, write: Writer, payload: &[i64], mask: u16) -> BuildResult<()> {
        if self.op_count >= self.max_traced_operations {
            self.ready()?;
            self.aborted = true;
            return Err(BuildError::TraceLimitExceeded {
                limit: self.max_traced_operations,
                location: SourceLocation::caller(),
            });
        }
        self.emit(write, payload, mask)?;
        self.op_count += 1;
        Ok(())
    }
}

/// A recorded Rust pulse program and its compilation target.
#[doc = include_str!("../python_links/Kernel.md")]
#[derive(Clone)]
pub struct Kernel<'a> {
    pub(crate) target: &'a Target,
    pub(crate) name: Result<std::ffi::CString, std::ffi::NulError>,
    pub(crate) signature: KernelSignature,
    pub(crate) words: Vec<i64>,
    pub(crate) parameters: Vec<ParameterInfo>,
    pub(crate) sources: Vec<(usize, &'static SourceLocation<'static>)>,
    pub(crate) timing_break_sources: Vec<(&'static str, u32)>,
    unit_warnings: Vec<UnitWarning>,
    pub(crate) warnings: Option<Arc<[SpecializationWarning]>>,
    pub(crate) used_links: Vec<i64>,
    pub(crate) random_indices: BTreeMap<String, i64>,
    pub(crate) broadcast_drive_lines: BTreeMap<(Vec<i64>, i64), f64>,
    pub(crate) shot_qudits: Vec<i64>,
    pub(crate) program_qudits: ProgramQudits,
    pub(crate) qudit_count: i64,
    pub(crate) slot_count: i64,
    pub(crate) op_count: usize,
    pub(crate) has_definition_calls: bool,
    pub(crate) has_rolled_classical_calls: bool,
    pub(crate) has_classical_timing_limits: bool,
    pub(crate) uses_float_duration: bool,
    pub(crate) uses_float_sigma: bool,
    pub(crate) reused_trace_for_line_delays: bool,
    pub(crate) trace_duration: std::time::Duration,
    pub(crate) has_selects: bool,
    pub(crate) max_duration_cycles: Option<i64>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct KernelSignature {
    pub(crate) name: &'static str,
    pub(crate) arguments: &'static str,
}

impl fmt::Display for KernelSignature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}({})", self.name, self.arguments)
    }
}

impl fmt::Display for Kernel<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<pulse kernel {}>", self.signature)
    }
}

#[derive(Clone, Debug)]
pub(crate) enum ProgramQudits {
    /// Physical or runtime qudits with an acquired drive or readout line.
    Lines(Arc<[i64]>),
    /// Physical allocations when no such lines were acquired.
    Allocated(Arc<[i64]>),
}

impl<'a> Kernel<'a> {
    /// Record a closure once using the target's carriers, calibrations, and clock.
    pub(crate) fn new(
        name: &'static str,
        target: &'a Target,
        record: impl FnOnce(&mut KernelBuilder<'a>) -> BuildResult<()>,
    ) -> BuildResult<Self> {
        let recorded_at = std::time::Instant::now();
        let mut builder = KernelBuilder::for_target(target);
        record(&mut builder)?;
        builder.words()?;
        let trace_duration = recorded_at.elapsed();
        let used_links = builder
            .classical_functions
            .iter()
            .map(|function| i64::from(function.link))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let slot_count = builder
            .qudits
            .keys()
            .filter(|(_, id)| *id < 0)
            .map(|(_, id)| -id)
            .max()
            .unwrap_or_default();
        let shot_qudits = target
            .shot_hardware
            .as_ref()
            .filter(|hardware| hardware.has_relaxation())
            .map(|_| builder.physical_qudits().collect())
            .unwrap_or_default();
        let line_qudits = builder.lines.iter().filter_map(|line| match line.kind {
            LineKind::Qudit(qudit, _, _) => Some(qudit),
            _ => None,
        });
        let count = line_qudits.clone().count();
        let program_qudits = if count == 0 {
            ProgramQudits::Allocated(builder.physical_qudits().collect())
        } else {
            let mut qudits = Vec::with_capacity(count);
            qudits.extend(line_qudits);
            ProgramQudits::Lines(qudits.into())
        };
        let has_selects = builder
            .sources
            .iter()
            .any(|&(start, _)| builder.words[start] & packed::OPCODE_MASK == packed::OP_SELECT);
        let mut timing_break_sources = vec![("", 0); builder.timing_break_sites.len()];
        for (source, site) in builder.timing_break_sites {
            timing_break_sources[site] = source;
        }
        let (unit_warnings, warnings) =
            builder.diagnostics.map_or_else(Default::default, |state| {
                (
                    state.unit.map_or_else(Vec::new, |unit| unit.warnings),
                    specialization_warnings::warnings_for(name, state.static_parameter_uses),
                )
            });
        Ok(Self {
            target,
            name: std::ffi::CString::new(name),
            signature: KernelSignature {
                name,
                arguments: "",
            },
            words: builder.words,
            parameters: builder
                .parameters
                .into_values()
                .map(|(info, _)| info)
                .collect(),
            sources: builder.sources,
            timing_break_sources,
            unit_warnings,
            warnings,
            used_links,
            has_classical_timing_limits: builder.classical_functions.iter().any(|function| {
                function.deadline_ns.is_some() || function.reaction_deadline_ns.is_some()
            }),
            random_indices: builder
                .classical_functions
                .into_iter()
                .filter_map(|function| Some((function.name, function.random_count?)))
                .collect(),
            broadcast_drive_lines: builder.broadcast_drive_lines,
            shot_qudits,
            program_qudits,
            qudit_count: builder.qudit_count,
            slot_count,
            op_count: builder.op_count,
            has_definition_calls: builder.has_definition_calls,
            has_rolled_classical_calls: builder.has_rolled_classical_calls,
            uses_float_duration: builder.uses_float_duration,
            uses_float_sigma: builder.uses_float_sigma,
            reused_trace_for_line_delays: false,
            trace_duration,
            has_selects,
            max_duration_cycles: builder.cycle_limit.map(|limit| limit.max_cycles),
        })
    }

    /// Record a replacement kernel for the same target with current host inputs.
    ///
    /// Pass a closure that calls a bare kernel with its new arguments. Existing
    /// recordings keep the values they captured at construction time.
    ///
    /// # Errors
    ///
    /// Returns recording errors or rejects a replacement built for another target.
    pub fn rebuild(
        &self,
        record: impl FnOnce(&'a Target) -> BuildResult<Self>,
    ) -> BuildResult<Self> {
        let replacement = record(self.target)?;
        if !std::ptr::eq(self.target, replacement.target) {
            return Err(BuildError::InvalidInput(
                "replacement kernel uses a different target",
            ));
        }
        Ok(replacement)
    }

    /// Packed words in the native compiler's shared record format.
    pub fn packed_words(&self) -> &[i64] {
        &self.words
    }

    /// One past the largest physical carrier ID recorded by this kernel, or zero.
    pub fn qudit_count(&self) -> i64 {
        self.qudit_count
    }

    /// Numeric parameters in declaration order.
    pub fn parameters(&self) -> &[ParameterInfo] {
        &self.parameters
    }

    /// Borrow the flattened runtime numeric slot names in binding order.
    pub fn runtime_parameter_names(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.parameters
            .iter()
            .map(|parameter| parameter.name.as_ref())
    }

    /// Number of physical carrier bindings required by the recorded runtime slots.
    pub const fn runtime_qudit_count(&self) -> i64 {
        self.slot_count
    }

    /// Unit warnings captured while recording the kernel.
    pub fn unit_warnings(&self) -> &[UnitWarning] {
        &self.unit_warnings
    }

    /// Explicit specialization warnings, one per argument for this recording.
    pub fn warnings(&self) -> &[SpecializationWarning] {
        self.warnings.as_deref().unwrap_or_default()
    }

    pub(crate) fn source_at(&self, word: u64) -> Option<&'static SourceLocation<'static>> {
        let word = usize::try_from(word).ok()?;
        let index = self
            .sources
            .partition_point(|&(start, _)| start <= word)
            .checked_sub(1)?;
        Some(self.sources[index].1)
    }
}

fn word(size: usize) -> BuildResult<i64> {
    i64::try_from(size).map_err(|_| BuildError::ValueOverflow)
}

fn bits(number: f64) -> i64 {
    number.to_bits() as i64
}

fn float_bits(number: f64) -> BuildResult<i64> {
    if !number.is_finite() {
        return Err(BuildError::InvalidInput("numeric operands must be finite"));
    }
    Ok(bits(number))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recording_without_lines_keeps_compact_root_allocations() -> BuildResult<()> {
        let target = Target::from_json(include_str!(
            "../../../../tests/parity/targets/transmon_surface17.json"
        ))
        .unwrap();
        let carriers = &target.carrier_ids()[..BULK_QUDIT_BINDINGS + 1];
        let kernel = Kernel::new("allocated_only", &target, |builder| {
            for &carrier in carriers {
                builder.qudit(carrier)?;
            }
            Ok(())
        })?;
        match kernel.program_qudits {
            ProgramQudits::Allocated(qudits) => assert_eq!(qudits.as_ref(), carriers),
            ProgramQudits::Lines(_) => panic!("the kernel does not acquire lines"),
        }
        Ok(())
    }

    #[test]
    fn compact_root_qudits_keep_identity_and_scoped_order() -> BuildResult<()> {
        let target = Target::from_json(include_str!(
            "../../../../tests/parity/targets/transmon_surface17.json"
        ))
        .unwrap();
        let carriers = target.carrier_ids();
        let mut builder = KernelBuilder::for_target(&target);
        let expired = builder.in_scope(|builder| {
            builder.runtime_qudit(2)?;
            builder.qudit(carriers[7])
        })?;
        let positions = [10, 1, 4, 7, 3, 8, 2, 5, 6];
        for position in positions {
            builder.qudit(carriers[position])?;
        }
        assert_ne!(builder.compact_root_qudits, 0);
        assert_eq!(
            builder.check_scope(expired.owner, expired.scope),
            Err(BuildError::OutOfScope),
        );

        let before = builder.next_id;
        let root = builder.in_scope(|builder| builder.qudit(carriers[7]))?;
        assert_eq!(root.scope, 0);
        assert_eq!(builder.next_id, before);
        assert_eq!(builder.runtime_qudit(2)?.scope, 0);

        let mut expected = positions.map(|position| carriers[position]).to_vec();
        expected.sort_unstable();
        expected.push(carriers[7]);
        assert_eq!(builder.physical_qudits().collect::<Vec<_>>(), expected);
        Ok(())
    }
}
