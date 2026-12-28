// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    ops::Bound::Excluded,
    panic::Location,
    sync::{Arc, Weak},
};

use cudaq_pulse_sys::packed_schema as packed;

use super::{
    CompileError, CompileOptions, CompiledKernel, Pass, Schedule, Scheduled, check_schedule,
    compile, compile_recorded, schedule_summary::drive_lanes_over_limit,
};
use crate::{
    BuildError, BuildResult, Detail, Error, ErrorKind, Kernel, LineRole, Module, Pulse, Site,
    SiteKind, SiteLineRole, SiteTree, Target, Time,
    exposure::{IdleInterval, fixed_idle_intervals, replacement_idle_intervals},
    formatting::{PythonOption, PythonString, PythonTuple},
    module::{FlatIdleFill, TargetControllerLimits},
    system::{QuantumSystem, SystemError, stagger},
};

mod other_loops;
mod rolled;
#[cfg(test)]
mod source_splice_replay;

const DRIVE_LANES: &str =
    "left alone: its fill would move another operation under this schedule policy's drive lanes";

/// Compile a recorded kernel and retain source sites for its idle-window report.
///
/// Use the returned kernel just as with [`compile`]. The site records are
/// added to a copy of the packed input used for this compilation. Authored
/// readout fetches are retained to diagnose a fill whose line is unavailable
/// at its source insertion point.
/// When a kernel shifts phase on a program with coupling lines, the phase
/// changes stay at their scheduled times so a later idle fill can see them.
pub fn compile_for_idle(
    kernel: &Kernel<'_>,
    options: &CompileOptions<'_>,
) -> Result<CompiledKernel, IdleReplacementError> {
    let recorded = IdleRecording::new(kernel, options.flatten_schedules)?;
    let has_operation = |expected| {
        kernel
            .sources
            .iter()
            .any(|&(offset, _)| kernel.words[offset] & packed::OPCODE_MASK == expected)
    };
    if has_operation(packed::OP_ALLOC_COUPLING) && has_operation(packed::OP_SHIFT_PHASE) {
        let passes: Vec<_> = options
            .passes
            .iter()
            .copied()
            .filter(|&pass| pass != Pass::FoldPhases)
            .collect();
        return Ok(compile_recorded(
            kernel,
            &CompileOptions {
                passes: &passes,
                ..*options
            },
            Some(recorded),
            None,
        )?);
    }
    Ok(compile_recorded(kernel, options, Some(recorded), None)?)
}

pub(super) struct IdleRecording {
    words: Vec<i64>,
    sources: Vec<(usize, &'static Location<'static>)>,
    sites: IdleSources,
}

#[derive(Clone, Debug)]
pub(super) struct PreparedIdleSource {
    source: Arc<Module>,
    placed: Weak<Module>,
}

impl PreparedIdleSource {
    pub(super) fn for_schedule(source: Option<&Arc<Module>>, placed: &Arc<Module>) -> Option<Self> {
        Some(Self {
            source: source?.clone(),
            placed: Arc::downgrade(placed),
        })
    }

    // Only replace windows from the schedule this source originally built.
    // Retiming and program windows swap the Arc, including on cloned schedules.
    fn for_module(&self, placed: &Arc<Module>) -> Option<&Module> {
        std::ptr::eq(self.placed.as_ptr(), Arc::as_ptr(placed)).then_some(self.source.as_ref())
    }
}

#[derive(Debug)]
pub(super) struct IdleSources {
    kernel: &'static str,
    sites: Vec<IdleSite>,
    readout_fetches: Vec<(ReadoutLine, AuthoredPoint)>,
    scope_parents: Vec<usize>,
    has_definition_calls: bool,
}

#[derive(Clone, Copy, Debug)]
struct AuthoredPoint {
    offset: usize,
    scope: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AuthoredAnchor {
    Before(usize),
    After(usize),
    End,
}

#[derive(Debug)]
struct IdleSite {
    location: &'static Location<'static>,
    point: AuthoredPoint,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ReadoutLine {
    carrier: i64,
    number: i64,
}

impl ReadoutLine {
    fn from_record(words: &[i64], offset: usize) -> Option<Self> {
        let header = words[offset];
        if header & packed::OPCODE_MASK != packed::OP_ALLOC_READOUT {
            return None;
        }
        let length = (header >> packed::PAYLOAD_LEN_SHIFT) & packed::PAYLOAD_LEN_MASK;
        Some(Self {
            carrier: words[offset + 1],
            number: if length == 7 { words[offset + 4] } else { 0 },
        })
    }

    fn with_carriers(self, carriers: &[i64]) -> Option<Self> {
        if self.carrier >= 0 {
            return Some(self);
        }
        let slot = usize::try_from(-1 - self.carrier).ok()?;
        Some(Self {
            carrier: *carriers.get(slot)?,
            ..self
        })
    }
}

impl IdleRecording {
    fn new(kernel: &Kernel<'_>, flatten_schedules: bool) -> IdleResult<Self> {
        let input = kernel.packed_words();
        let mut result = Self {
            words: Vec::with_capacity(input.len()),
            sources: Vec::with_capacity(kernel.sources.len()),
            sites: IdleSources {
                kernel: kernel.signature.name,
                sites: Vec::new(),
                readout_fetches: Vec::new(),
                scope_parents: vec![0],
                has_definition_calls: kernel.has_definition_calls,
            },
        };
        let mut copied = 0;
        let mut scope = 0;
        for &(offset, location) in &kernel.sources {
            result.words.extend_from_slice(&input[copied..offset]);
            result.sources.push((result.words.len(), location));
            copied = offset;
            let header = input[offset];
            let opcode = header & packed::OPCODE_MASK;
            let point = AuthoredPoint { offset, scope };
            match opcode {
                packed::OP_FOR_BEGIN | packed::OP_IF_BEGIN => {
                    scope = result.sites.enter_scope(scope);
                }
                packed::OP_BLOCK_BEGIN if !flatten_schedules => {
                    scope = result.sites.enter_scope(scope);
                }
                packed::OP_ELSE => {
                    scope = result.sites.enter_scope(result.sites.scope_parents[scope]);
                }
                packed::OP_FOR_END | packed::OP_IF_END => {
                    scope = result.sites.scope_parents[scope];
                }
                packed::OP_BLOCK_END if !flatten_schedules => {
                    scope = result.sites.scope_parents[scope];
                }
                packed::OP_ALLOC_READOUT => {
                    if let Some(line) = ReadoutLine::from_record(input, offset) {
                        result.sites.readout_fetches.push((line, point));
                    }
                }
                _ => {}
            }
            let kind = match opcode {
                packed::OP_DRIVE => packed::SITE_KIND_D,
                packed::OP_READOUT => packed::SITE_KIND_R,
                packed::OP_WAIT | packed::OP_VARIABLE_WAIT => packed::SITE_KIND_W,
                packed::OP_SYNC => packed::SITE_KIND_S,
                packed::OP_SHIFT_PHASE
                | packed::OP_SET_PHASE
                | packed::OP_SHIFT_FREQ
                | packed::OP_SET_FREQ => packed::SITE_KIND_F,
                _ => continue,
            };
            let length =
                ((header >> packed::PAYLOAD_LEN_SHIFT) & packed::PAYLOAD_LEN_MASK) as usize;
            copied += if length == packed::EXTENDED_PAYLOAD {
                2 + input[offset + 1] as usize
            } else {
                1 + length
            };
            result.words.extend_from_slice(&input[offset..copied]);
            let site =
                i32::try_from(result.sites.sites.len()).map_err(|_| BuildError::ValueOverflow)?;
            packed::write_site(&mut result.words, &[i64::from(site), kind], 0)
                .map_err(BuildError::Encoding)?;
            result.sites.sites.push(IdleSite { location, point });
        }
        result.words.extend_from_slice(&input[copied..]);
        Ok(result)
    }

    pub(super) fn words(&self) -> &[i64] {
        &self.words
    }

    pub(super) fn source_at(&self, word: u64) -> Option<&'static Location<'static>> {
        let word = usize::try_from(word).ok()?;
        let index = self.sources.partition_point(|&(offset, _)| offset <= word);
        Some(self.sources[index.checked_sub(1)?].1)
    }

    pub(super) fn into_sites(self) -> Arc<IdleSources> {
        Arc::new(self.sites)
    }
}

impl IdleSources {
    fn enter_scope(&mut self, parent: usize) -> usize {
        let scope = self.scope_parents.len();
        self.scope_parents.push(parent);
        scope
    }

    fn common_scope(&self, mut left: usize, mut right: usize) -> usize {
        // Every scope has a larger ID than its parent.
        while left != right {
            if left > right {
                left = self.scope_parents[left];
            } else {
                right = self.scope_parents[right];
            }
        }
        left
    }

    fn site(&self, site: &Site) -> Option<&IdleSite> {
        self.sites.get(usize::try_from(site.number?).ok()?)
    }

    fn insertion_point(
        &self,
        start: Option<&Site>,
        end: Option<&Site>,
        trailing: bool,
    ) -> Option<AuthoredPoint> {
        let point = match self.insertion_anchor(start, end, trailing, false)? {
            AuthoredAnchor::Before(site) => self.sites[site].point,
            AuthoredAnchor::After(site) => {
                let before = self.sites[site].point;
                AuthoredPoint {
                    offset: before.offset + 1,
                    ..before
                }
            }
            AuthoredAnchor::End => AuthoredPoint {
                offset: usize::MAX,
                scope: 0,
            },
        };
        Some(point)
    }

    fn insertion_anchor(
        &self,
        start: Option<&Site>,
        end: Option<&Site>,
        trailing: bool,
        wraps: bool,
    ) -> Option<AuthoredAnchor> {
        let locate = |site: &Site| {
            let index = usize::try_from(site.number?).ok()?;
            let scope = self.sites.get(index)?.point.scope;
            Some((index, scope))
        };
        let start = start.and_then(locate);
        let end = end.and_then(locate);
        let scope = start
            .zip(end)
            .map_or(0, |((_, start), (_, end))| self.common_scope(start, end));
        if !wraps && let Some((site, _)) = end.filter(|&(_, end)| end == scope) {
            return Some(AuthoredAnchor::Before(site));
        }
        if let Some((site, _)) = start.filter(|&(_, start)| start == scope) {
            return Some(AuthoredAnchor::After(site));
        }
        trailing.then_some(AuthoredAnchor::End)
    }
}

struct ReadoutFetchCheck<'a> {
    host: &'a IdleSources,
    carriers: &'a [i64],
    at: AuthoredPoint,
}

impl ReadoutFetchCheck<'_> {
    fn validate(&self, donor: &Kernel<'_>) -> IdleResult<()> {
        for &(offset, location) in &donor.sources {
            let Some(line) = ReadoutLine::from_record(donor.packed_words(), offset) else {
                continue;
            };
            let held = self.host.readout_fetches.iter().any(|(fetch, point)| {
                fetch.with_carriers(self.carriers) == Some(line)
                    && point.offset < self.at.offset
                    && self.host.common_scope(point.scope, self.at.scope) == point.scope
            });
            if !held {
                return Err(CompileError::UnsupportedConstruct {
                    message: format!(
                        "idle replacement: fill {}() fetches a readout line the kernel does not hold \
                         (fetch the qudit's readout line in the kernel, before the window); in this version \
                         a fill plays on its own qudit's drive line and readout line and nothing else",
                        donor.signature.name,
                    ),
                    location,
                }
                .into());
            }
        }
        Ok(())
    }
}

/// Record a fill using the supplied target, physical carrier, and window length in cycles.
/// A bare `#[kernel]` function taking `(carrier: i64, window_cycles: i64)` fits this callback.
/// The returned kernel must use that target and fit its fixed operations within
/// the window. Drive fills can borrow other idle drive lines. A reading fill
/// can use held drive and readout lines and send unanswered classical requests.
pub type IdleFill<'a> =
    dyn for<'target> Fn(&'target Target, i64, i64) -> BuildResult<Kernel<'target>> + 'a;

/// Like [`IdleFill`], with the carrier's zero-based stagger colour as the final argument.
pub type StaggeredIdleFill<'a> =
    dyn for<'target> Fn(&'target Target, i64, i64, usize) -> BuildResult<Kernel<'target>> + 'a;

/// Where a fill shorter than its idle interval is placed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum IdleAlign {
    /// Place the recorded fill at the start of the interval.
    Start,
    /// Centre the recorded fill and round its offset down to the common line grid.
    #[default]
    Center,
    /// Place the recorded fill against the end of the interval.
    End,
}

/// Select and optionally fill the idle intervals of a fixed, flat schedule.
#[doc = include_str!("../python_links/compiler/IdleReplacement.md")]
#[derive(Clone, Copy, Default)]
pub struct IdleReplacement<'a> {
    /// Inclusive minimum number of idle cycles.
    #[doc = include_str!("../python_links/compiler/IdleReplacement/threshold_cycles.md")]
    pub threshold_cycles: i64,
    /// Physical carriers to consider. None considers every drive line.
    #[doc = include_str!("../python_links/compiler/IdleReplacement/qudits.md")]
    pub qudits: Option<&'a [i64]>,
    /// Placement of a fill that is shorter than the idle interval.
    #[doc = include_str!("../python_links/compiler/IdleReplacement/align.md")]
    pub align: IdleAlign,
    /// Include intervals that start with the program.
    #[doc = include_str!("../python_links/compiler/IdleReplacement/leading.md")]
    pub leading: bool,
    /// Include intervals that end with the program.
    #[doc = include_str!("../python_links/compiler/IdleReplacement/trailing.md")]
    pub trailing: bool,
    /// A fixed drive fill or a synchronized readout and conditional reset drive.
    #[doc = include_str!("../python_links/compiler/IdleReplacement/fill.md")]
    pub fill: Option<&'a IdleFill<'a>>,
}

impl IdleReplacement<'_> {
    /// Display this rule with the supplied qualified name for its fill callback.
    ///
    /// A rule that lists windows has no fill name and displays `None`.
    pub fn display_named<'a>(&'a self, fill_name: &'a str) -> IdleReplacementDisplay<'a> {
        IdleReplacementDisplay {
            fill_name: if self.fill.is_some() {
                fill_name
            } else {
                "None"
            },
            threshold_cycles: self.threshold_cycles,
            threshold_time: None,
            qudits: self.qudits,
            leading: self.leading,
            trailing: self.trailing,
            align: self.align,
            stagger: None,
        }
    }
}

impl fmt::Display for IdleReplacement<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.display_named("<unnamed fill>").fmt(formatter)
    }
}

/// A centred drive fill whose pattern can differ by carrier or carrier group.
#[doc = include_str!("../python_links/compiler/StaggeredIdleReplacement.md")]
#[derive(Clone, Copy)]
pub struct StaggeredIdleReplacement<'a> {
    /// Inclusive minimum number of idle cycles.
    pub threshold_cycles: i64,
    /// Physical carriers to consider. None considers every drive line.
    pub qudits: Option<&'a [i64]>,
    /// Each group takes one colour. Every carrier left out of these groups has its own node.
    pub groups: &'a [&'a [i64]],
    /// Include intervals that start with the program.
    pub leading: bool,
    /// Include intervals that end with the program.
    pub trailing: bool,
    /// Callback recording the fill for a carrier, window length, and colour.
    pub fill: &'a StaggeredIdleFill<'a>,
}

impl<'a> StaggeredIdleReplacement<'a> {
    /// Create a centred rule that colours each carrier individually.
    pub fn new(fill: &'a StaggeredIdleFill<'a>) -> Self {
        Self {
            threshold_cycles: 0,
            qudits: None,
            groups: &[],
            leading: false,
            trailing: false,
            fill,
        }
    }
}

impl StaggeredIdleReplacement<'_> {
    /// Display this rule with the supplied qualified name for its staggered fill.
    pub fn display_named<'a>(&'a self, fill_name: &'a str) -> IdleReplacementDisplay<'a> {
        IdleReplacementDisplay {
            fill_name,
            threshold_cycles: self.threshold_cycles,
            threshold_time: None,
            qudits: self.qudits,
            leading: self.leading,
            trailing: self.trailing,
            align: IdleAlign::Center,
            stagger: Some(self.groups),
        }
    }
}

impl fmt::Display for StaggeredIdleReplacement<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.display_named("<unnamed fill>").fmt(formatter)
    }
}

/// Display view of an idle replacement rule and its callback name.
#[derive(Clone, Copy, Debug)]
pub struct IdleReplacementDisplay<'a> {
    fill_name: &'a str,
    threshold_cycles: i64,
    threshold_time: Option<&'a Time>,
    qudits: Option<&'a [i64]>,
    leading: bool,
    trailing: bool,
    align: IdleAlign,
    stagger: Option<&'a [&'a [i64]]>,
}

impl<'a> IdleReplacementDisplay<'a> {
    /// Use the original time threshold in the display after converting it to cycles.
    pub fn with_threshold_time(mut self, threshold: &'a Time) -> Self {
        self.threshold_time = Some(threshold);
        self
    }
}

impl fmt::Display for IdleReplacementDisplay<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "IdleReplacement({}, threshold=", self.fill_name)?;
        if let Some(time) = self.threshold_time {
            write!(formatter, "{time}")?;
        } else {
            write!(formatter, "{}", self.threshold_cycles)?;
        }
        if let Some(qudits) = self.qudits {
            formatter.write_str(", qudits=(")?;
            for (index, qudit) in qudits.iter().enumerate() {
                if index != 0 {
                    formatter.write_str(", ")?;
                }
                write!(formatter, "{qudit}")?;
            }
            formatter.write_str(")")?;
        }
        if self.leading {
            formatter.write_str(", leading=True")?;
        }
        if self.trailing {
            formatter.write_str(", trailing=True")?;
        }
        match self.align {
            IdleAlign::Start => formatter.write_str(", align='start'")?,
            IdleAlign::Center => {}
            IdleAlign::End => formatter.write_str(", align='end'")?,
        }
        if let Some(groups) = self.stagger {
            if groups.is_empty() {
                formatter.write_str(", stagger=True")?;
            } else {
                formatter.write_str(", stagger=[")?;
                for (index, group) in groups.iter().enumerate() {
                    if index != 0 {
                        formatter.write_str(", ")?;
                    }
                    write!(formatter, "{}", PythonTuple(group))?;
                }
                formatter.write_str("]")?;
            }
        }
        formatter.write_str(")")
    }
}

/// What a replacement rule did with a candidate window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum IdleWindowStatus {
    /// The rule placed its fill.
    Filled,
    /// The rule only lists windows.
    NoFill,
    /// The rule excludes idle time before the carrier's first operation.
    Leading,
    /// The rule excludes idle time after the carrier's last operation.
    Trailing,
    /// The drive-only fill would enter a window next to a branch arm.
    #[doc = include_str!("../python_links/compiler/IdleWindowStatus/BranchAdjacent.md")]
    BranchAdjacent,
    /// The callback produced no drives or readouts.
    #[doc = include_str!("../python_links/compiler/IdleWindowStatus/EmptyFill.md")]
    EmptyFill,
    /// The readout fill does not fit in the available window.
    #[doc = include_str!("../python_links/compiler/IdleWindowStatus/ReadoutDoesNotFit.md")]
    ReadoutDoesNotFit,
    /// A readout line used by the fill is unavailable in the window.
    ReadoutUnavailable,
    /// A reading fill would change authored timing or violate a controller limit.
    #[doc = include_str!("../python_links/compiler/IdleWindowStatus/ResetRefused.md")]
    ResetRefused,
    /// A drive fill would exceed the available lanes under a resource-constrained policy.
    #[doc = include_str!("../python_links/compiler/IdleWindowStatus/DriveLaneConflict.md")]
    DriveLaneConflict,
    /// The retained loop's windows differ between iterations.
    RoundsDiffer,
    /// A synchronization starts the next iteration before the fill can be written.
    ToneChangesNextRound,
    /// The reshaped candidate exceeded the authored timing comparison limit.
    #[doc = include_str!("../python_links/compiler/IdleWindowStatus/AuthoredTimingUncompared.md")]
    AuthoredTimingUncompared,
    /// Another carrier used by the fill is busy during part of the window.
    OtherCarrierBusy(i64),
    /// The window shares a drive line's idle interval with another fill.
    ConflictingFill(i64),
}

/// A zero-based stagger colour and the number of colours used by the rule.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IdleColour {
    /// Zero-based colour assigned to this carrier or group.
    pub index: usize,
    /// Number of colours used by the rule.
    pub count: usize,
}

/// Authored operation that ends an idle interval.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IdleBoundary {
    /// The operation's name, such as `"sync"` or `"drive"`.
    pub operation: &'static str,
    /// Where the Rust kernel wrote the operation, when compiled with
    /// [`compile_for_idle`].
    pub location: Option<&'static Location<'static>>,
    /// Recorded kernel whose source has the boundary.
    pub kernel: Option<&'static str>,
}

impl fmt::Display for IdleBoundary {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}()", self.operation)?;
        if let Some((location, kernel)) = self.location.zip(self.kernel) {
            write!(formatter, " at line {} of {kernel}()", location.line())?;
        }
        Ok(())
    }
}

/// One idle interval reported by a replacement rule.
#[doc = include_str!("../python_links/compiler/IdleWindow.md")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IdleWindow {
    /// Idle interval considered for the fill.
    pub interval: IdleInterval,
    /// Whether the rule placed a fill or why it skipped the interval.
    pub status: IdleWindowStatus,
    /// Absolute cycle at which the recorded fill starts, when it placed operations.
    #[doc = include_str!("../python_links/compiler/IdleWindow/fill_start_cycles.md")]
    pub fill_start_cycles: Option<i64>,
    /// The colour of a placed staggered fill.
    pub colour: Option<IdleColour>,
    /// Operation at the end of this window, when one was scheduled there.
    #[doc = include_str!("../python_links/compiler/IdleWindow/before.md")]
    pub before: Option<IdleBoundary>,
    /// Rust kernel selected to fill the interval, if it was recorded.
    pub fill_name: Option<&'static str>,
    rounds: usize,
    refusal: Option<WindowRefusal>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WindowRefusal {
    ReadoutDuration(i64),
    HeldReadout,
    UnusedReadout(&'static str),
    ControllerLimit,
    BusyLine {
        start: i64,
        end: i64,
        coupling_pair: Option<[i64; 2]>,
    },
    LineSync {
        cycle: i64,
        coupling_pair: Option<[i64; 2]>,
    },
    CompetingWindow(IdleInterval),
}

impl IdleWindow {
    /// Length of the window in program cycles.
    #[doc = include_str!("../python_links/compiler/IdleWindow/cycles.md")]
    pub const fn cycles(&self) -> i64 {
        self.interval.end_cycles - self.interval.start_cycles
    }

    /// Number of occurrences represented by the window.
    #[doc = include_str!("../python_links/compiler/IdleWindow/rounds.md")]
    pub const fn rounds(&self) -> usize {
        self.rounds
    }

    /// Report the fill kernel or the reason the window was left alone.
    ///
    /// An unavailable readout line receives a general description when
    /// the schedule has no authored fetch information.
    #[doc = include_str!("../python_links/compiler/IdleWindow/result.md")]
    pub fn result(&self) -> String {
        let fill = self.fill_name.unwrap_or("idle fill");
        match self.status {
            IdleWindowStatus::Filled => {
                let mut description = format!("filled by {fill}()");
                if let Some(colour) = self.colour {
                    description.push_str(&format!(", colour {} of {}", colour.index, colour.count));
                }
                description
            }
            IdleWindowStatus::NoFill => "not filled: the rule has no fill".into(),
            IdleWindowStatus::Leading => {
                "left alone: before the qudit's first operation (leading=True fills it)".into()
            }
            IdleWindowStatus::Trailing => {
                "left alone: after the qudit's last operation (trailing=True fills it)".into()
            }
            IdleWindowStatus::BranchAdjacent => {
                "left alone: in or next to an arm of a branch".into()
            }
            IdleWindowStatus::EmptyFill => format!(
                "left alone: {fill}() plays no pulse in a window of {} cycles",
                self.cycles()
            ),
            IdleWindowStatus::ReadoutDoesNotFit => match self.refusal {
                Some(WindowRefusal::ReadoutDuration(cycles)) => {
                    let extra = cycles - self.cycles();
                    format!(
                        "left alone: {fill}() takes {cycles} cycles here, {extra} more than the window"
                    )
                }
                _ => format!("left alone: {fill}() does not fit its readout inside the window"),
            },
            IdleWindowStatus::ReadoutUnavailable => match self.refusal {
                Some(WindowRefusal::HeldReadout) => format!(
                    "left alone: {fill}() uses the qudit's readout line, which is not free when the \
                     window begins (a sync of the kernel holds it, the qudit's own readout, or the \
                     time the controller takes to act on one)"
                ),
                Some(WindowRefusal::UnusedReadout(kernel)) => format!(
                    "left alone: {fill}() uses a line that {kernel}() fetches and never uses, so \
                     the program without the fill does not have it (a sync of that line with the \
                     qudit's drive line in the kernel, before the window, is enough)"
                ),
                _ => format!(
                    "left alone: {fill}() uses a readout line that is unavailable in the window"
                ),
            },
            IdleWindowStatus::ResetRefused => match self.refusal {
                Some(WindowRefusal::ControllerLimit) => format!(
                    "left alone: with {fill}() written in, the program does not fit the control system"
                ),
                _ => format!(
                    "left alone: {fill}() would change authored timing or violate a controller limit"
                ),
            },
            IdleWindowStatus::DriveLaneConflict => DRIVE_LANES.into(),
            IdleWindowStatus::RoundsDiffer => "left alone: its rounds differ".into(),
            IdleWindowStatus::ToneChangesNextRound => {
                "left alone: its tone plays or changes at the start of the next round".into()
            }
            IdleWindowStatus::AuthoredTimingUncompared => rolled::UNCOMPARED_WINDOW.into(),
            IdleWindowStatus::OtherCarrierBusy(carrier) => match self.refusal {
                Some(WindowRefusal::BusyLine {
                    start,
                    end,
                    coupling_pair,
                }) => {
                    let line = fill_line_name(carrier, coupling_pair);
                    format!(
                        "left alone: {fill}() drives {line}, and qudit {carrier} is busy from {start} to {end}"
                    )
                }
                Some(WindowRefusal::LineSync {
                    cycle,
                    coupling_pair,
                }) => {
                    let line = fill_line_name(carrier, coupling_pair);
                    format!(
                        "left alone: {fill}() drives {line}, and a sync of qudit {carrier}'s drive line meets at {cycle}"
                    )
                }
                _ => format!(
                    "left alone: {fill}() uses qudit {carrier}, which is busy in the window"
                ),
            },
            IdleWindowStatus::ConflictingFill(carrier) => match self.refusal {
                Some(WindowRefusal::CompetingWindow(other)) if self.interval.qudit == carrier => {
                    format!(
                        "left alone: the fill of qudit {}'s window from {} to {} drives this qudit's drive line",
                        other.qudit, other.start_cycles, other.end_cycles,
                    )
                }
                Some(WindowRefusal::CompetingWindow(other)) => format!(
                    "left alone: {fill}() drives qudit {carrier}'s drive line, which the fill of \
                     qudit {}'s window from {} to {} drives too",
                    other.qudit, other.start_cycles, other.end_cycles,
                ),
                _ => format!(
                    "left alone: {fill}() shares qudit {carrier}'s drive line with another fill"
                ),
            },
        }
    }
}

fn fill_line_name(carrier: i64, coupling_pair: Option<[i64; 2]>) -> String {
    match coupling_pair {
        Some([first, second]) => format!("the coupling line of qudits {first} and {second}"),
        None => format!("qudit {carrier}'s drive line"),
    }
}

impl fmt::Display for IdleWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let before = self.before.map(|boundary| boundary.to_string());
        let filled = if self.status == IdleWindowStatus::Filled {
            "True"
        } else {
            "False"
        };
        write!(
            f,
            "IdleWindow(qudit={}, start={}, end={}, rounds={}, before={}, filled={filled}, result={})",
            self.interval.qudit,
            self.interval.start_cycles,
            self.interval.end_cycles,
            self.rounds(),
            PythonOption(before.as_deref().map(PythonString)),
            PythonString(&self.result()),
        )
    }
}

/// The concrete schedule and the windows considered for that call.
#[derive(Clone, Debug)]
pub struct IdleOutcome {
    /// Concrete schedule after placing eligible fills.
    pub schedule: Scheduled,
    /// Candidate intervals and their dispositions.
    #[doc = include_str!("../python_links/compiler/IdleOutcome/windows.md")]
    pub windows: Vec<IdleWindow>,
}

impl IdleOutcome {
    /// View the considered windows as a displayable report.
    pub fn window_report(&self) -> IdleWindows<'_> {
        IdleWindows(&self.windows)
    }
}

/// Display of the idle windows considered in one replacement.
#[derive(Clone, Copy, Debug)]
#[doc = include_str!("../python_links/compiler/IdleWindows.md")]
pub struct IdleWindows<'a>(&'a [IdleWindow]);

impl fmt::Display for IdleWindows<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return formatter.write_str("no idle windows");
        }
        let mut table = vec![
            [
                "qudit", "start", "end", "cycles", "rounds", "before", "result",
            ]
            .map(str::to_owned),
        ];
        table.extend(self.0.iter().map(|window| {
            [
                window.interval.qudit.to_string(),
                window.interval.start_cycles.to_string(),
                window.interval.end_cycles.to_string(),
                window.cycles().to_string(),
                window.rounds().to_string(),
                window.before.map_or_else(
                    || "the end of the program".into(),
                    |source| source.to_string(),
                ),
                window.result(),
            ]
        }));
        let mut widths = [0; 6];
        for row in &table {
            for (width, cell) in widths.iter_mut().zip(row) {
                *width = (*width).max(cell.chars().count());
            }
        }
        for (line, row) in table.iter().enumerate() {
            if line > 0 {
                writeln!(formatter)?;
            }
            for (column, &width) in widths.iter().enumerate() {
                let cell = &row[column];
                if column < 5 {
                    write!(formatter, "{cell:>width$}  ")?;
                } else {
                    write!(formatter, "{cell:<width$}  ")?;
                }
            }
            formatter.write_str(&row[6])?;
        }
        Ok(())
    }
}

/// Failure while identifying idle intervals or constructing their fills.
#[derive(Debug)]
#[non_exhaustive]
pub enum IdleReplacementError {
    /// A fill callback failed while recording its kernel.
    Build(BuildError),
    /// Compilation or specialization of a fill failed.
    Compile(CompileError),
    /// An underlying Pulse operation failed.
    Native(Error),
    /// A target or control-system property could not be resolved.
    System(SystemError),
    /// The fill uses an unsupported operation, placement, or configuration.
    InvalidFill(&'static str),
    /// The candidate fills would exceed the available drive lanes.
    DriveLaneConflict,
}

impl fmt::Display for IdleReplacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Build(error) => error.fmt(f),
            Self::Compile(error) => error.fmt(f),
            Self::Native(error) => error.fmt(f),
            Self::System(error) => error.fmt(f),
            Self::InvalidFill(reason) => f.write_str(reason),
            Self::DriveLaneConflict => f.write_str(DRIVE_LANES),
        }
    }
}

impl std::error::Error for IdleReplacementError {}

impl From<BuildError> for IdleReplacementError {
    fn from(error: BuildError) -> Self {
        Self::Build(error)
    }
}

impl From<CompileError> for IdleReplacementError {
    fn from(error: CompileError) -> Self {
        Self::Compile(error)
    }
}

impl From<Error> for IdleReplacementError {
    fn from(error: Error) -> Self {
        Self::Native(error)
    }
}

impl From<SystemError> for IdleReplacementError {
    fn from(error: SystemError) -> Self {
        Self::System(error)
    }
}

type IdleResult<T> = Result<T, IdleReplacementError>;

struct RecordedFill {
    bytes: Vec<u8>,
    qudit: i64,
    start_cycles: i64,
    end_cycles: i64,
    duration_cycles: i64,
    sites: usize,
    pulses: usize,
    readout: bool,
    checked_readout_host: Option<&'static str>,
    coupling_pair: Option<[i64; 2]>,
    other_qudits: BTreeSet<i64>,
    readout_qudits: BTreeSet<i64>,
}

#[derive(Clone, Copy)]
enum Fill<'a> {
    Ordinary(&'a IdleFill<'a>),
    Staggered(&'a StaggeredIdleFill<'a>, usize),
}

impl Scheduled {
    fn prepared_idle_source(&self) -> Option<&Module> {
        self.idle_source.as_ref()?.for_module(&self.module)
    }

    /// Place independently recorded drive fills while preserving authored event times.
    /// Drive-line synchronization points divide its idle time into separate windows.
    #[doc = include_str!("../python_links/compiler/Scheduled/replace_idle.md")]
    pub fn replace_idle(
        &self,
        target: &Target,
        rule: &IdleReplacement<'_>,
    ) -> IdleResult<IdleOutcome> {
        self.replace_idle_rules(target, std::slice::from_ref(rule))
    }

    /// Apply several rules to the original idle intervals and check the result once.
    /// When given together, each rule must supply a fill and name its own carriers.
    #[doc = include_str!("../python_links/compiler/Scheduled/replace_idle_rules.md")]
    pub fn replace_idle_rules(
        &self,
        target: &Target,
        rules: &[IdleReplacement<'_>],
    ) -> IdleResult<IdleOutcome> {
        self.replace_idle_impl(target, rules, None)
    }

    /// Place centred drive fills coloured by the system's pairwise ZZ rates.
    /// Supply the inline system whose target was used to compile this schedule.
    pub fn replace_staggered_idle(
        &self,
        system: &QuantumSystem,
        rule: &StaggeredIdleReplacement<'_>,
    ) -> IdleResult<IdleOutcome> {
        if system.qudits().is_empty() {
            return Err(IdleReplacementError::InvalidFill(
                "staggered idle replacement needs an inline quantum system",
            ));
        }
        if rule.qudits.is_some_and(|qudits| {
            qudits.is_empty() || qudits.iter().any(|&qudit| system.qudit(qudit).is_none())
        }) {
            return Err(IdleReplacementError::InvalidFill(
                "staggered idle replacement needs nonempty, known carriers when selected",
            ));
        }
        let target = system.target()?;
        let base = IdleReplacement {
            threshold_cycles: rule.threshold_cycles,
            qudits: rule.qudits,
            leading: rule.leading,
            trailing: rule.trailing,
            ..IdleReplacement::default()
        };
        self.replace_idle_impl(&target, &[base], Some((system, rule)))
    }

    fn replace_idle_impl(
        &self,
        target: &Target,
        rules: &[IdleReplacement<'_>],
        staggered: Option<(&QuantumSystem, &StaggeredIdleReplacement<'_>)>,
    ) -> IdleResult<IdleOutcome> {
        let Some(min_cycles) = rules.iter().map(|rule| rule.threshold_cycles).min() else {
            return Err(IdleReplacementError::InvalidFill(
                "idle replacement needs at least one rule",
            ));
        };
        let first = &rules[0];
        let by_qudit = if rules.len() == 1 {
            BTreeMap::new()
        } else {
            disjoint_rules(rules)?
        };
        let carriers: Vec<_> = by_qudit.keys().copied().collect();
        let qudits = if carriers.is_empty() {
            first.qudits
        } else {
            Some(carriers.as_slice())
        };
        if target.clock_ghz() != self.clock_ghz {
            return Err(IdleReplacementError::InvalidFill(
                "idle fills need the scheduled program's clock",
            ));
        }
        let duration = self.duration_cycles()?;
        let (authored, coupling_members) = self.module.sites_with_coupling_members()?;
        if staggered.is_none()
            && authored
                .sites
                .iter()
                .any(|site| matches!(site.kind, SiteKind::Loop { .. }))
        {
            return rolled::replace(self, target, &authored, duration, min_cycles, |qudit| {
                qudits
                    .is_none_or(|selected| selected.contains(&qudit))
                    .then(|| by_qudit.get(&qudit).copied().unwrap_or(first))
            });
        }
        let authored_branches = authored
            .sites
            .iter()
            .any(|site| matches!(site.kind, SiteKind::Branch { .. }));
        let intervals = replacement_idle_intervals(
            &authored,
            min_cycles,
            target.carrier_ids(),
            &coupling_members,
        )?;
        let drive_carriers: BTreeSet<_> = authored
            .lines
            .iter()
            .filter_map(|line| line.carrier.filter(|_| line.role == SiteLineRole::Drive))
            .collect();
        let colours = staggered
            .map(|(system, staggered)| {
                let allowed = authored
                    .lines
                    .iter()
                    .filter(|line| line.role == SiteLineRole::Drive)
                    .filter_map(|line| line.carrier)
                    .filter(|qudit| qudits.is_none_or(|selected| selected.contains(qudit)))
                    .collect();
                stagger::colours(system, &allowed, staggered.groups)
                    .map_err(IdleReplacementError::InvalidFill)
            })
            .transpose()?;
        let syncs = line_syncs(&authored, SiteLineRole::Drive)?;
        let readout_syncs = line_syncs(&authored, SiteLineRole::Readout)?;
        let operation_starts = idle_operation_starts(&authored);
        let branch_starts = if authored_branches {
            branch_drive_starts(&authored)
        } else {
            BTreeSet::new()
        };
        let mut windows = Vec::new();
        let mut recorded = Vec::new();
        let mut claims = BTreeMap::<i64, Vec<(usize, IdleInterval)>>::new();
        let mut all_idle_intervals = None;
        for span in intervals.iter().copied().filter(|span| {
            drive_carriers.contains(&span.qudit)
                && qudits.is_none_or(|carriers| carriers.contains(&span.qudit))
        }) {
            let rule = by_qudit.get(&span.qudit).copied().unwrap_or(first);
            let colour = colours.as_ref().map(|colours| IdleColour {
                index: colours.carriers[&span.qudit],
                count: colours.count,
            });
            let fill = staggered
                .zip(colour)
                .map(|((_, rule), colour)| Fill::Staggered(rule.fill, colour.index))
                .or_else(|| rule.fill.map(Fill::Ordinary));
            let split_points = syncs
                .get(&span.qudit)
                .into_iter()
                .flat_map(|cycles| {
                    cycles.range((Excluded(span.start_cycles), Excluded(span.end_cycles)))
                })
                .map(|(&cycle, _)| cycle)
                .chain(std::iter::once(span.end_cycles));
            let mut start = span.start_cycles;
            for end in split_points {
                let interval = IdleInterval {
                    qudit: span.qudit,
                    start_cycles: start,
                    end_cycles: end,
                };
                start = end;
                if end - interval.start_cycles < rule.threshold_cycles {
                    continue;
                }
                let leading = if authored_branches { interval } else { span }.start_cycles == 0;
                let trailing =
                    if authored_branches { interval } else { span }.end_cycles == duration;
                let boundary = syncs
                    .get(&span.qudit)
                    .and_then(|timed| timed.get(&end))
                    .or_else(|| operation_starts.get(&(span.qudit, end)))
                    .map(|&index| &authored.sites[index]);
                let status = if leading && !rule.leading {
                    IdleWindowStatus::Leading
                } else if trailing && !rule.trailing {
                    IdleWindowStatus::Trailing
                } else {
                    IdleWindowStatus::NoFill
                };
                let mut window = IdleWindow {
                    interval,
                    status,
                    fill_start_cycles: None,
                    colour: None,
                    before: boundary.map(|site| self.idle_boundary(site)),
                    fill_name: None,
                    rounds: 1,
                    refusal: None,
                };
                let placement = if status == IdleWindowStatus::NoFill
                    && let Some(fill) = fill
                {
                    let fetches = self.readout_fetch_check(
                        &authored,
                        interval,
                        &syncs,
                        boundary,
                        end == duration,
                    );
                    record(
                        target,
                        &mut window,
                        rule.align,
                        fill,
                        fetches,
                        branch_starts.contains(&(span.qudit, span.end_cycles)),
                    )?
                } else {
                    None
                };
                if let Some(fill) = placement {
                    if let Some(qudit) = fill.readout_qudits.iter().copied().find(|&qudit| {
                        !readout_available(
                            &authored,
                            IdleInterval { qudit, ..interval },
                            &readout_syncs,
                        )
                    }) {
                        window.status = IdleWindowStatus::ReadoutUnavailable;
                        if readout_syncs.contains_key(&qudit) {
                            if qudit == interval.qudit {
                                window.refusal = Some(WindowRefusal::HeldReadout);
                            }
                        } else if let Some(kernel) = fill.checked_readout_host {
                            window.refusal = Some(WindowRefusal::UnusedReadout(kernel));
                        }
                    } else if let Err(carrier) = claim_fill_lines(
                        windows.len(),
                        interval,
                        &fill,
                        &intervals,
                        &syncs,
                        &drive_carriers,
                        &mut claims,
                    ) {
                        window.status = IdleWindowStatus::OtherCarrierBusy(carrier);
                        if fill.coupling_pair.is_some() || drive_carriers.contains(&carrier) {
                            // A short free gap on the other line can precede its busy
                            // span even when that gap could never be filled.
                            if all_idle_intervals.is_none() {
                                all_idle_intervals = Some(replacement_idle_intervals(
                                    &authored,
                                    0,
                                    target.carrier_ids(),
                                    &coupling_members,
                                )?);
                            }
                            window.refusal = drive_refusal(
                                all_idle_intervals.as_deref().unwrap_or_default(),
                                &syncs,
                                IdleInterval {
                                    qudit: carrier,
                                    ..interval
                                },
                                fill.coupling_pair,
                            );
                        }
                    } else {
                        window.status = IdleWindowStatus::Filled;
                        window.fill_start_cycles = Some(fill.start_cycles);
                        window.colour = colour;
                        recorded.push((windows.len(), fill));
                    }
                }
                windows.push(window);
            }
        }
        reject_shared_fills(claims, &mut windows);
        recorded.retain(|(index, _)| windows[*index].status == IdleWindowStatus::Filled);
        if recorded.is_empty() {
            return Ok(IdleOutcome {
                schedule: self.clone(),
                windows,
            });
        }
        let fills: Vec<_> = recorded.iter().map(|(_, fill)| fill).collect();
        let check_drive_lanes = matches!(self.schedule.policy, "rcp" | "alap_rcp")
            && self.schedule.max_drives > 0
            && fills
                .iter()
                .all(|fill| !fill.readout && fill.coupling_pair.is_none())
            && !authored
                .lines
                .iter()
                .any(|line| line.role == SiteLineRole::Coupling);
        let place = |fills: &[&RecordedFill]| {
            self.place_idle_fills(target, &authored, duration, fills, check_drive_lanes, false)
        };
        let schedule = match place(&fills) {
            Err(IdleReplacementError::DriveLaneConflict) => {
                let mut accepted = Vec::new();
                let mut schedule = self.clone();
                for (index, fill) in &recorded {
                    accepted.push(fill);
                    match place(&accepted) {
                        Ok(placed) => schedule = placed,
                        Err(IdleReplacementError::DriveLaneConflict) => {
                            accepted.pop();
                            windows[*index].status = IdleWindowStatus::DriveLaneConflict;
                            windows[*index].fill_start_cycles = None;
                            windows[*index].colour = None;
                        }
                        Err(error) => return Err(error),
                    }
                }
                schedule
            }
            Err(error) if fills.iter().any(|fill| fill.readout) && reading_fill_refused(&error) => {
                let mut accepted: Vec<_> = fills.into_iter().filter(|fill| !fill.readout).collect();
                let mut schedule = place(&accepted)?;
                for (index, fill) in recorded.iter().filter(|(_, fill)| fill.readout) {
                    accepted.push(fill);
                    match place(&accepted) {
                        Ok(placed) => schedule = placed,
                        Err(error) if reading_fill_refused(&error) => {
                            accepted.pop();
                            windows[*index].status = IdleWindowStatus::ResetRefused;
                            if matches!(&error, IdleReplacementError::Native(error)
                                if error.kind() == ErrorKind::ControllerLimit)
                            {
                                windows[*index].refusal = Some(WindowRefusal::ControllerLimit);
                            }
                            windows[*index].fill_start_cycles = None;
                            windows[*index].colour = None;
                        }
                        Err(error) => return Err(error),
                    }
                }
                schedule
            }
            result => result?,
        };
        Ok(IdleOutcome { schedule, windows })
    }

    fn readout_fetch_check(
        &self,
        tree: &SiteTree,
        interval: IdleInterval,
        syncs: &LineSyncs,
        end: Option<&Site>,
        trailing: bool,
    ) -> Option<ReadoutFetchCheck<'_>> {
        // Calibrations loaded by name can acquire lines in native code. The
        // authored packed stream is complete only without those definitions.
        let host = self.target.idle_sites.as_deref()?;
        if host.has_definition_calls {
            return None;
        }
        let start = syncs
            .get(&interval.qudit)
            .and_then(|cycles| cycles.get(&interval.start_cycles))
            .map(|&index| &tree.sites[index])
            .or_else(|| {
                tree.sites.iter().rev().find(|site| {
                    let end = site
                        .start_cycles
                        .zip(site.duration_cycles)
                        .and_then(|(at, duration)| at.checked_add(duration));
                    end == Some(interval.start_cycles)
                        && site
                            .line
                            .and_then(|line| tree.lines.get(line))
                            .is_some_and(|line| {
                                line.role == SiteLineRole::Drive
                                    && line.carrier == Some(interval.qudit)
                            })
                })
            });
        Some(ReadoutFetchCheck {
            host,
            carriers: self.carriers(),
            at: host.insertion_point(start, end, trailing)?,
        })
    }

    fn idle_boundary(&self, site: &Site) -> IdleBoundary {
        let operation = match site.operation.as_str() {
            "drive" => "drive",
            "readout" => "readout",
            "probe" => "probe",
            "wait" => "wait",
            _ => "sync",
        };
        let sources = self.target.idle_sites.as_deref();
        let location = sources
            .and_then(|sources| sources.site(site))
            .map(|site| site.location);
        IdleBoundary {
            operation,
            location,
            kernel: sources.map(|sources| sources.kernel),
        }
    }

    fn place_idle_fills(
        &self,
        target: &Target,
        authored: &SiteTree,
        duration: i64,
        fills: &[&RecordedFill],
        check_drive_lanes: bool,
        retained: bool,
    ) -> IdleResult<Self> {
        if fills.is_empty() {
            return Ok(self.clone());
        }
        let inputs: Vec<_> = fills
            .iter()
            .map(|fill| FlatIdleFill {
                bytes: &fill.bytes,
                qudit: fill.qudit,
                start_cycles: fill.start_cycles,
                end_cycles: fill.end_cycles,
            })
            .collect();
        let module = self.module.insert_idle_fills(&inputs)?;
        let mut schedule = self.clone();
        schedule.module = Arc::new(module);
        schedule.callback_source = None;
        schedule.loaded = None;
        schedule.clear_compiled_binding();
        check_schedule(
            &schedule.module,
            schedule.schedule.readout_latency,
            target,
            TargetControllerLimits::for_target(target).as_ref(),
        )?;
        let replaced = schedule.module.site_tree()?;
        let added_sites = fills.iter().map(|fill| fill.sites).sum();
        let added_pulses = fills.iter().map(|fill| fill.pulses).sum();
        let coupling = fills.iter().any(|fill| fill.coupling_pair.is_some());
        let (original_detail, detail) = if retained {
            (
                self.module.summary_detail(true, false)?,
                schedule.module.summary_detail(true, false)?,
            )
        } else {
            (self.detail()?, schedule.detail()?)
        };
        if schedule.duration_cycles()? != duration
            || !authored_stays(authored, &replaced, added_sites, coupling)
            || !pulses_stay(&original_detail, &detail, added_pulses, coupling)
        {
            return Err(IdleReplacementError::InvalidFill(
                "an idle fill changed the authored schedule",
            ));
        }
        if check_drive_lanes && drive_lanes_over_limit(&detail, &replaced, self.target())? {
            return Err(IdleReplacementError::DriveLaneConflict);
        }
        Ok(schedule.apply_instruction_limits()?)
    }
}

fn reading_fill_refused(error: &IdleReplacementError) -> bool {
    match error {
        IdleReplacementError::Native(error) => matches!(
            error.kind(),
            ErrorKind::ControllerLimit | ErrorKind::Timing | ErrorKind::InvalidValue
        ),
        IdleReplacementError::InvalidFill(reason) => {
            *reason == "an idle fill changed the authored schedule"
        }
        _ => false,
    }
}

fn claim_fill_lines(
    window: usize,
    anchor: IdleInterval,
    fill: &RecordedFill,
    available: &[IdleInterval],
    syncs: &LineSyncs,
    drive_carriers: &BTreeSet<i64>,
    claims: &mut BTreeMap<i64, Vec<(usize, IdleInterval)>>,
) -> Result<(), i64> {
    let mut companions = Vec::with_capacity(fill.other_qudits.len());
    for &qudit in &fill.other_qudits {
        if fill.coupling_pair.is_none() && !drive_carriers.contains(&qudit) {
            return Err(qudit);
        }
        let start = available
            .partition_point(|span| (span.qudit, span.end_cycles) <= (qudit, anchor.start_cycles));
        let Some(mut span) = available.get(start).copied().filter(|span| {
            span.qudit == qudit
                && span.start_cycles <= anchor.start_cycles
                && span.end_cycles >= anchor.end_cycles
        }) else {
            return Err(qudit);
        };
        if let Some(syncs) = syncs.get(&qudit) {
            if syncs
                .range((Excluded(anchor.start_cycles), Excluded(anchor.end_cycles)))
                .next()
                .is_some()
            {
                return Err(qudit);
            }
            if let Some((&start, _)) = syncs.range(..=anchor.start_cycles).next_back() {
                span.start_cycles = span.start_cycles.max(start);
            }
            if let Some((&end, _)) = syncs.range(anchor.end_cycles..).next() {
                span.end_cycles = span.end_cycles.min(end);
            }
        }
        companions.push(span);
    }
    for interval in std::iter::once(anchor).chain(companions) {
        claims
            .entry(interval.qudit)
            .or_default()
            .push((window, interval));
    }
    Ok(())
}

fn reject_shared_fills(
    claims: BTreeMap<i64, Vec<(usize, IdleInterval)>>,
    windows: &mut [IdleWindow],
) {
    for (qudit, mut uses) in claims {
        uses.sort_unstable_by_key(|(_, span)| span.start_cycles);
        for (position, &(first, left)) in uses.iter().enumerate() {
            for &(second, _) in uses[position + 1..]
                .iter()
                .take_while(|(_, right)| right.start_cycles < left.end_cycles)
            {
                let first_borrows = windows[first].interval.qudit != qudit;
                let second_borrows = windows[second].interval.qudit != qudit;
                for (index, competing) in [
                    second_borrows.then_some((first, second)),
                    first_borrows.then_some((second, first)),
                ]
                .into_iter()
                .flatten()
                {
                    windows[index].status = IdleWindowStatus::ConflictingFill(qudit);
                    windows[index].fill_start_cycles = None;
                    windows[index].colour = None;
                    windows[index].refusal =
                        Some(WindowRefusal::CompetingWindow(windows[competing].interval));
                }
            }
        }
    }
}

type LineSyncs = BTreeMap<i64, BTreeMap<i64, usize>>;

fn drive_refusal(
    available: &[IdleInterval],
    syncs: &LineSyncs,
    window: IdleInterval,
    coupling_pair: Option<[i64; 2]>,
) -> Option<WindowRefusal> {
    let start = available.partition_point(|span| {
        (span.qudit, span.end_cycles) <= (window.qudit, window.start_cycles)
    });
    let mut free_until = window.start_cycles;
    for span in available[start..]
        .iter()
        .take_while(|span| span.qudit == window.qudit && span.start_cycles < window.end_cycles)
    {
        if span.start_cycles > free_until {
            return Some(WindowRefusal::BusyLine {
                start: free_until,
                end: span.start_cycles,
                coupling_pair,
            });
        }
        free_until = span.end_cycles;
    }
    if free_until < window.end_cycles {
        return Some(WindowRefusal::BusyLine {
            start: free_until,
            end: window.end_cycles,
            coupling_pair,
        });
    }
    syncs
        .get(&window.qudit)?
        .range((Excluded(window.start_cycles), Excluded(window.end_cycles)))
        .next()
        .map(|(&cycle, _)| WindowRefusal::LineSync {
            cycle,
            coupling_pair,
        })
}

fn line_syncs(tree: &SiteTree, role: SiteLineRole) -> IdleResult<LineSyncs> {
    let mut by_carrier = LineSyncs::new();
    let mut ends = vec![0; tree.lines.len()];
    for (index, site) in tree.sites.iter().enumerate() {
        if let SiteKind::Sync(lines) = &site.kind {
            let cycles = site.start_cycles.unwrap_or_else(|| {
                lines
                    .iter()
                    .flatten()
                    .map(|&line| ends[line])
                    .max()
                    .unwrap_or(0)
            });
            for &line in lines.iter().flatten() {
                ends[line] = cycles;
                let spec = tree.lines[line];
                if let Some(qudit) = spec.carrier.filter(|_| spec.role == role) {
                    by_carrier
                        .entry(qudit)
                        .or_default()
                        .entry(cycles)
                        .or_insert(index);
                }
            }
        } else if let (Some(line), Some(start)) = (site.line, site.start_cycles) {
            ends[line] = start.checked_add(site.duration_cycles.unwrap_or(0)).ok_or(
                Error::InvalidNativeOutput {
                    operation: "read idle synchronization times",
                    reason: "a line operation ends outside the program cycle range",
                },
            )?;
        }
    }
    Ok(by_carrier)
}

fn idle_operation_starts(tree: &SiteTree) -> BTreeMap<(i64, i64), usize> {
    let mut result = BTreeMap::new();
    for (index, site) in tree.sites.iter().enumerate() {
        let Some(start) = site.start_cycles else {
            continue;
        };
        let line = site.line.and_then(|index| tree.lines.get(index));
        let tone = match site.operation.as_str() {
            "wait" if line.is_some_and(|line| line.role == SiteLineRole::Drive) => None,
            "drive" | "readout" | "probe" => site
                .tone
                .and_then(|index| tree.lines.get(index))
                .filter(|tone| tone.role == SiteLineRole::Drive),
            _ => continue,
        };
        for carrier in [line, tone]
            .into_iter()
            .flatten()
            .filter_map(|line| line.carrier)
        {
            result.entry((carrier, start)).or_insert(index);
        }
    }
    result
}

fn branch_drive_starts(tree: &SiteTree) -> BTreeSet<(i64, i64)> {
    let mut starts = BTreeSet::new();
    let mut arm_end = 0;
    for (index, site) in tree.sites.iter().enumerate() {
        if matches!(site.kind, SiteKind::Branch { .. }) {
            arm_end = arm_end.max(site.subtree_end);
        } else if index < arm_end
            && site.operation == "drive"
            && let Some(line) = site.line.and_then(|line| tree.lines.get(line))
            && line.role == SiteLineRole::Drive
            && let Some(start) = line.carrier.zip(site.start_cycles)
        {
            starts.insert(start);
        }
    }
    starts
}

fn readout_available(tree: &SiteTree, interval: IdleInterval, syncs: &LineSyncs) -> bool {
    if let Some(cycles) = syncs.get(&interval.qudit) {
        return cycles
            .range((
                Excluded(interval.start_cycles),
                Excluded(interval.end_cycles),
            ))
            .next()
            .is_none();
    }
    // An ordinary readout can also hold the line without a synchronization.
    tree.sites.iter().any(|site| {
        site.line
            .and_then(|index| tree.lines.get(index))
            .is_some_and(|line| {
                line.role == SiteLineRole::Readout && line.carrier == Some(interval.qudit)
            })
    })
}

fn disjoint_rules<'rules, 'fill>(
    rules: &'rules [IdleReplacement<'fill>],
) -> IdleResult<BTreeMap<i64, &'rules IdleReplacement<'fill>>> {
    let mut by_qudit = BTreeMap::new();
    for rule in rules {
        if rule.fill.is_none() {
            return Err(IdleReplacementError::InvalidFill(
                "a rule without a fill must be given alone",
            ));
        }
        let Some(qudits) = rule.qudits.filter(|qudits| !qudits.is_empty()) else {
            return Err(IdleReplacementError::InvalidFill(
                "each of several rules must name its carriers",
            ));
        };
        for &qudit in qudits {
            if by_qudit.insert(qudit, rule).is_some() {
                return Err(IdleReplacementError::InvalidFill(
                    "each carrier can be named by only one rule",
                ));
            }
        }
    }
    Ok(by_qudit)
}

fn record(
    target: &Target,
    window: &mut IdleWindow,
    align: IdleAlign,
    fill: Fill<'_>,
    fetches: Option<ReadoutFetchCheck<'_>>,
    before_branch: bool,
) -> IdleResult<Option<RecordedFill>> {
    let interval = window.interval;
    let carrier = interval.qudit;
    if carrier < 0 || target.carrier_ids().binary_search(&carrier).is_err() {
        return Err(BuildError::InvalidInput("qudit index is not a physical carrier").into());
    }
    let length = interval.end_cycles - interval.start_cycles;
    let mut kernel = match fill {
        Fill::Ordinary(fill) => fill(target, carrier, length),
        Fill::Staggered(fill, colour) => fill(target, carrier, length, colour),
    }?;
    if !std::ptr::eq(target, kernel.target) {
        return Err(IdleReplacementError::InvalidFill(
            "an idle fill must use its supplied target",
        ));
    }
    window.fill_name = Some(kernel.signature.name);
    // Keep the donor's internal symbol independent of the factory's function name.
    kernel.name = Ok(c"idle_fill".to_owned());
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let donor = compile(&kernel, &options)?.lower(&[])?;
    let (tree, coupling_members) = donor.module.sites_with_coupling_members()?;
    if before_branch
        && !kernel.has_definition_calls
        && kernel.used_links.is_empty()
        && !kernel.sources.iter().any(|&(offset, _)| {
            matches!(
                kernel.words[offset] & packed::OPCODE_MASK,
                packed::OP_SYNC | packed::OP_IF_BEGIN | packed::OP_PROBE | packed::OP_ACQUIRE
            )
        })
        && tree.sites.iter().any(|site| site.operation == "drive")
        && tree.sites.iter().all(|site| {
            matches!(site.kind, SiteKind::Timed)
                && !site.variable
                && matches!(site.operation.as_str(), "drive" | "wait")
                && site
                    .line
                    .and_then(|line| tree.lines.get(line))
                    .is_some_and(|line| {
                        line.role == SiteLineRole::Drive && line.carrier == Some(carrier)
                    })
        })
    {
        window.status = IdleWindowStatus::BranchAdjacent;
        return Ok(None);
    }
    let reads_out = tree.sites.iter().any(|site| {
        matches!(site.operation.as_str(), "readout" | "pulse.readout")
            && site
                .line
                .is_some_and(|line| tree.lines[line].role == SiteLineRole::Readout)
    });
    let checked_readout_host = if reads_out && let Some(fetches) = fetches {
        fetches.validate(&kernel)?;
        Some(fetches.host.kernel)
    } else {
        None
    };
    // The submit may begin at the end of a reading fill's physical window.
    let fill_duration = if reads_out {
        tree.sites.iter().try_fold(0, |end, site| {
            if !matches!(site.kind, SiteKind::Timed) {
                return Ok(end);
            }
            site.start_cycles
                .zip(site.duration_cycles)
                .and_then(|(start, duration)| start.checked_add(duration))
                .map(|stop| end.max(stop))
                .ok_or(IdleReplacementError::InvalidFill(
                    "a reading idle fill needs fixed timing",
                ))
        })?
    } else {
        donor.duration_cycles()?
    };
    if fill_duration > length {
        if reads_out {
            window.status = IdleWindowStatus::ReadoutDoesNotFit;
            window.refusal = Some(WindowRefusal::ReadoutDuration(fill_duration));
            return Ok(None);
        }
        return Err(IdleReplacementError::InvalidFill(
            "the fill is longer than its idle interval",
        ));
    }
    let mut drives = 0;
    let mut readouts = 0;
    let mut drive_qudits = BTreeSet::new();
    let mut readout_qudits = BTreeSet::new();
    let mut coupling_pair = None;
    if reads_out {
        for line in &tree.lines {
            match (line.role, line.carrier) {
                (SiteLineRole::Drive, Some(qudit)) => {
                    drive_qudits.insert(qudit);
                }
                (SiteLineRole::Readout, Some(qudit)) => {
                    readout_qudits.insert(qudit);
                }
                _ => {
                    return Err(IdleReplacementError::InvalidFill(
                        "a reading idle fill needs ordinary drive and readout lines",
                    ));
                }
            }
        }
    }
    for (index, site) in tree.sites.iter().enumerate() {
        let operation = site
            .operation
            .strip_prefix("pulse.")
            .unwrap_or(&site.operation);
        if reads_out && matches!(site.kind, SiteKind::Sync(_) | SiteKind::Branch { .. }) {
            continue;
        }
        if !matches!(site.kind, SiteKind::Timed) || site.variable {
            return Err(IdleReplacementError::InvalidFill(
                "idle fills need fixed drives, waits, or an active reset",
            ));
        }
        let Some(line) = site.line.and_then(|index| tree.lines.get(index)) else {
            return Err(IdleReplacementError::InvalidFill(
                "an idle fill must use ordinary drive lines",
            ));
        };
        match (line.role, line.carrier, operation) {
            (SiteLineRole::Drive, Some(qudit), "drive" | "wait") => {
                drive_qudits.insert(qudit);
                drives += usize::from(operation == "drive");
            }
            (SiteLineRole::Readout, Some(_), "readout") if reads_out => {
                readouts += 1;
            }
            (SiteLineRole::Readout, Some(_), "wait") if reads_out => {}
            (SiteLineRole::Coupling, _, "drive") if !reads_out => {
                let Some([a, b]) = coupling_members.get(&index).map(Vec::as_slice) else {
                    return Err(IdleReplacementError::InvalidFill(
                        "an idle pump needs two static coupling-line qudits",
                    ));
                };
                let pair = [(*a).min(*b), (*a).max(*b)];
                if !pair.contains(&carrier) || coupling_pair.is_some_and(|other| other != pair) {
                    return Err(IdleReplacementError::InvalidFill(
                        "an idle pump must drive one coupling line that reaches its selected qudit",
                    ));
                }
                coupling_pair = Some(pair);
                drives += 1;
            }
            _ => {
                return Err(IdleReplacementError::InvalidFill(
                    "idle fills support fixed drive-line pulses and waits",
                ));
            }
        }
    }
    if let Some(pair) = coupling_pair
        && (drive_qudits.iter().any(|qudit| !pair.contains(qudit))
            || tree
                .sites
                .iter()
                .any(|site| matches!(site.operation.as_str(), "wait" | "pulse.wait")))
    {
        return Err(IdleReplacementError::InvalidFill(
            "an idle pump needs fixed drives on its two carriers",
        ));
    }
    let mut carriers = drive_qudits.clone();
    carriers.extend(coupling_pair.into_iter().flatten());
    if !carriers.remove(&carrier) && (reads_out || !carriers.is_empty()) {
        return Err(IdleReplacementError::InvalidFill(
            "an idle fill must use its selected carrier's drive line",
        ));
    }
    if drives + readouts == 0 {
        window.status = IdleWindowStatus::EmptyFill;
        return Ok(None);
    }
    // The anchor times the window even if the fill uses only other lines.
    // A coupling carrier still needs a free window without contributing a
    // drive grid unless its own drive line participates.
    drive_qudits.insert(carrier);
    let lines = drive_qudits
        .into_iter()
        .map(|qudit| (qudit, LineRole::Drive))
        .chain(
            readout_qudits
                .iter()
                .map(|&qudit| (qudit, LineRole::Readout)),
        );
    let grid = common_fill_grid(target, lines, coupling_pair)?;
    let slack = length - fill_duration;
    let extra = match align {
        IdleAlign::Start => 0,
        IdleAlign::Center => slack / 2 / grid * grid,
        IdleAlign::End => slack,
    };
    let sites = tree
        .sites
        .iter()
        .filter(|site| !matches!(site.operation.as_str(), "wait" | "pulse.wait"))
        .count();
    Ok(Some(RecordedFill {
        bytes: donor.serialize()?,
        qudit: carrier,
        start_cycles: interval.start_cycles + extra,
        end_cycles: interval.end_cycles,
        duration_cycles: fill_duration,
        sites,
        pulses: drives + readouts,
        readout: reads_out,
        checked_readout_host,
        coupling_pair,
        other_qudits: carriers,
        readout_qudits,
    }))
}

fn common_fill_grid(
    target: &Target,
    lines: impl Iterator<Item = (i64, LineRole)>,
    coupling: Option<[i64; 2]>,
) -> IdleResult<i64> {
    let invalid = || {
        IdleReplacementError::InvalidFill("the fill line grid is outside the program cycle range")
    };
    let mut grid = 1_u64;
    let coupling_grid = coupling
        .and_then(|pair| target.export_coupling_pair(pair))
        .map(|line| {
            line["grid_cycles"]
                .as_u64()
                .filter(|&grid| grid != 0)
                .unwrap_or_else(|| {
                    line["controller"]
                        .as_u64()
                        .and_then(|owner| {
                            target.export_control_system()["controllers"].get(owner as usize)
                        })
                        .and_then(|controller| controller["grid_cycles"].as_u64())
                        .filter(|&grid| grid != 0)
                        .unwrap_or(1)
                })
        });
    let grids = lines
        .map(|(carrier, role)| {
            target
                .line_grid(carrier, role)
                .map_or(1, |line| line.grid_cycles.max(1))
        })
        .chain(coupling_grid);
    for stride in grids {
        let (mut a, mut b) = (grid, stride);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        grid = (grid / a).checked_mul(stride).ok_or_else(invalid)?;
    }
    i64::try_from(grid).map_err(|_| invalid())
}

fn authored_stays(before: &SiteTree, after: &SiteTree, added_sites: usize, coupling: bool) -> bool {
    let authored = |operation: &str| !matches!(operation, "wait" | "pulse.wait");
    let original = before.sites.iter().filter(|site| authored(&site.operation));
    let updated: Vec<_> = after
        .sites
        .iter()
        .filter(|site| authored(&site.operation))
        .collect();
    if original.clone().count() + added_sites != updated.len() {
        return false;
    }
    let mut updated = updated.into_iter();
    let same_line = |old: Option<usize>, new: Option<usize>| {
        if coupling {
            old.map(|index| &before.lines[index]) == new.map(|index| &after.lines[index])
        } else {
            old == new
        }
    };
    original.into_iter().all(|old| {
        updated.by_ref().any(|new| {
            let same_kind = match (&old.kind, &new.kind) {
                (
                    SiteKind::Branch {
                        then_arm: first,
                        else_arm: second,
                    },
                    SiteKind::Branch { then_arm, else_arm },
                ) => first.len() == then_arm.len() && second.len() == else_arm.len(),
                (SiteKind::Sync(old), SiteKind::Sync(new)) if coupling => {
                    old.len() == new.len()
                        && old.iter().zip(new).all(|(&old, &new)| same_line(old, new))
                }
                (SiteKind::Loop { trips: old, .. }, SiteKind::Loop { trips: new, .. }) => {
                    old == new
                }
                _ => new.kind == old.kind,
            };
            same_kind
                && new.operation == old.operation
                && same_line(old.line, new.line)
                && same_line(old.tone, new.tone)
                && new.start_cycles == old.start_cycles
                && new.duration_cycles == old.duration_cycles
                && new.shifts == old.shifts
                && new.number == old.number
        })
    })
}

fn pulses_stay(before: &Detail, after: &Detail, added_pulses: usize, coupling: bool) -> bool {
    fn shape<'a>(detail: &'a Detail, pulse: &Pulse) -> Option<&'a crate::export::Waveform> {
        pulse.waveform.and_then(|index| detail.waveform(index))
    }
    if (!coupling && before.lines != after.lines)
        || before.pulses.len() + added_pulses != after.pulses.len()
    {
        return false;
    }
    let mut updated = after.pulses.iter();
    before.pulses.iter().all(|old| {
        updated.by_ref().any(|new| {
            old.kind == new.kind
                && old.qudit == new.qudit
                && if coupling {
                    old.line.map(|index| &before.lines[index])
                        == new.line.map(|index| &after.lines[index])
                } else {
                    old.line == new.line
                }
                && old.start_cycles == new.start_cycles
                && old.duration_cycles == new.duration_cycles
                && old.frequency_hz == new.frequency_hz
                && old.phase_rad == new.phase_rad
                && shape(before, old) == shape(after, new)
        })
    })
}
