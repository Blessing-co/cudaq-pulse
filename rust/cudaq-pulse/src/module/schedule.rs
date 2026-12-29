// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{mem, ops::Range, ptr};

use cudaq_pulse_sys as sys;

use super::{Buffer, Module, c_string, check_status};
use crate::{Error, ErrorCode, Target};

/// Policy and resource limits for native pulse scheduling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScheduleOptions<'a> {
    /// Native scheduling policy: `asap`, `alap`, `rcp`, or `alap_rcp`.
    pub policy: &'a str,
    /// Drive lanes available to resource-constrained scheduling.
    pub max_drives: i64,
    /// Readout lanes available to resource-constrained scheduling.
    pub max_readouts: i64,
    /// Readout latency in program cycles.
    pub readout_latency: i64,
    /// Line switch penalty in program cycles for resource-constrained schedules.
    pub switch_penalty: i64,
}

impl Default for ScheduleOptions<'_> {
    fn default() -> Self {
        Self {
            policy: "asap",
            max_drives: 0,
            max_readouts: 0,
            readout_latency: 0,
            switch_penalty: 0,
        }
    }
}

impl ScheduleOptions<'_> {
    /// Schedule as soon as possible, using the target's resource settings.
    pub fn for_target(target: &Target) -> Self {
        let settings = target.schedule_settings();
        Self {
            max_drives: settings.drive_lanes,
            max_readouts: settings.readout_lanes,
            readout_latency: settings.readout_latency_cycles,
            switch_penalty: settings.line_switch_penalty_cycles,
            ..Self::default()
        }
    }

    fn with_native<T>(
        &self,
        run: impl FnOnce(&sys::cqp_schedule_options) -> T,
    ) -> Result<T, Error> {
        let allocated;
        let policy = match self.policy {
            "asap" => c"asap",
            "alap" => c"alap",
            "rcp" => c"rcp",
            "alap_rcp" => c"alap_rcp",
            name => {
                allocated = c_string(name, "schedule policy")?;
                &allocated
            }
        };
        Ok(run(&sys::cqp_schedule_options {
            size: mem::size_of::<sys::cqp_schedule_options>(),
            policy: policy.as_ptr(),
            max_drives: self.max_drives,
            max_readouts: self.max_readouts,
            readout_latency: self.readout_latency,
            switch_penalty: self.switch_penalty,
        }))
    }
}

fn check_schedule_status(status: sys::cqp_status) -> Result<(), Error> {
    check_status(status).map_err(|error| match error {
        Error::Native(error) => match error.error_code() {
            Some(
                code @ (ErrorCode::Timing | ErrorCode::ScheduleBlock | ErrorCode::ControlSystem),
            ) => Error::Compilation { error, code },
            _ => Error::Native(error),
        },
        error => error,
    })
}

/// The line on which a branch waits for a readout result.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ResultWaitLine {
    /// A drive line for the given carrier.
    Drive(i64),
    /// A readout line for the given carrier.
    Readout(i64),
    /// Another kind of line, optionally associated with a carrier.
    Other(Option<i64>),
}

impl ResultWaitLine {
    const fn native(self) -> (sys::cqp_result_wait_line_kind, i64) {
        match self {
            Self::Drive(qudit) => (sys::CQP_RESULT_WAIT_DRIVE, qudit),
            Self::Readout(qudit) => (sys::CQP_RESULT_WAIT_READOUT, qudit),
            Self::Other(Some(qudit)) => (sys::CQP_RESULT_WAIT_OTHER, qudit),
            Self::Other(None) => (sys::CQP_RESULT_WAIT_OTHER, -1),
        }
    }
}

/// A lower bound on when a line may branch on a particular readout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadoutResultWait {
    /// Native operation ID assigned by the result-wait preparation.
    pub readout_operation: i64,
    /// Affected branch line.
    pub line: ResultWaitLine,
    /// Delay after the readout ends, in program cycles.
    pub cycles: i64,
}

/// How the native schedule represents loops and definitions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventLayout {
    /// Loops are expanded into individual timed events.
    Flat,
    /// Loops are retained as nodes with nested events.
    Loops,
    /// Loops and calls are retained, with definition ranges after the root.
    Calls,
}

/// One node of the schedule in preorder.
///
/// A timed node displays as a `ScheduledEvent` record.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/Event.md")]
pub struct Event {
    /// The operation or structural node represented by this event.
    pub kind: EventKind,
    /// Start in program cycles, if supplied by the compiler.
    #[doc = include_str!("../python_links/Event/start_cycles.md")]
    pub start_cycles: Option<i64>,
    /// One optional start shift per enclosing loop, outermost first.
    pub shifts: Vec<Option<i64>>,
    /// Index immediately after this node and its descendants.
    pub subtree_end: usize,
}

impl Event {
    /// Native operation name for a timed event.
    #[doc = include_str!("../python_links/Event/operation.md")]
    pub fn operation(&self) -> Option<&str> {
        match &self.kind {
            EventKind::Timed { kind, .. } => Some(kind),
            _ => None,
        }
    }

    /// Line index for a timed event, or link index for a classical event.
    #[doc = include_str!("../python_links/Event/line.md")]
    pub fn line(&self) -> Option<i64> {
        match self.kind {
            EventKind::Timed { line, .. } => Some(line),
            _ => None,
        }
    }

    /// Physical carrier of a timed event, when known.
    #[doc = include_str!("../python_links/Event/qudit.md")]
    pub fn qudit(&self) -> Option<i64> {
        match self.kind {
            EventKind::Timed { qudit, .. } => qudit,
            _ => None,
        }
    }

    /// Length of a timed event in program cycles, when known.
    #[doc = include_str!("../python_links/Event/duration_cycles.md")]
    pub fn duration_cycles(&self) -> Option<i64> {
        match self.kind {
            EventKind::Timed {
                duration_cycles, ..
            } => duration_cycles,
            _ => None,
        }
    }

    /// Classical link index for a submit or answer.
    #[doc = include_str!("../python_links/Event/link.md")]
    pub fn link(&self) -> Option<i64> {
        match self.operation()? {
            "submit" | "answer" => self.line(),
            _ => None,
        }
    }

    /// Start cycle of a timed event, when scheduled.
    #[doc = include_str!("../python_links/Event/start.md")]
    pub fn start(&self) -> Option<i64> {
        self.operation()?;
        self.start_cycles
    }

    /// End cycle of a timed event, when scheduled and representable.
    #[doc = include_str!("../python_links/Event/end.md")]
    pub fn end(&self) -> Option<i64> {
        self.start()?.checked_add(self.duration_cycles()?)
    }
}

impl std::fmt::Display for Event {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use crate::formatting::{PythonOption, PythonString};

        let EventKind::Timed {
            kind,
            line,
            qudit,
            duration_cycles,
        } = &self.kind
        else {
            return std::fmt::Debug::fmt(self, f);
        };
        write!(
            f,
            "ScheduledEvent(kind={}, line={line}, qudit={}, start_cycles={}, duration_cycles={})",
            PythonString(kind),
            qudit.unwrap_or(-1),
            PythonOption(self.start_cycles),
            PythonOption(*duration_cycles)
        )
    }
}

/// Payload of a schedule node.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EventKind {
    /// A single scheduled operation.
    Timed {
        /// Native event name, such as `drive` or `readout`.
        kind: String,
        /// Native line index, or -1 if the event has no resolved line.
        line: i64,
        /// Physical carrier ID, when known.
        qudit: Option<i64>,
        /// Operation length in program cycles, when known.
        duration_cycles: Option<i64>,
    },
    /// A loop retained as a node with nested events.
    Loop {
        /// Number of iterations of the loop body.
        trips: i64,
    },
    /// A call retained as a reference to a scheduled definition.
    Call {
        /// Name of the scheduled definition.
        callee: String,
        /// Native line indices passed to the call.
        lines: Vec<i64>,
    },
}

/// A scheduled definition and its preorder range in the event table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EventDefinition {
    /// Symbol name that retained call nodes use.
    pub name: String,
    /// Range of this definition's entries in [`EventTable::events`].
    pub events: Range<usize>,
}

/// An owned schedule snapshot, including any retained loops and definitions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EventTable {
    /// How loops and calls are represented in this snapshot.
    pub layout: EventLayout,
    events: Vec<Event>,
    root_end: usize,
    /// Scheduled definitions referenced by retained calls.
    pub definitions: Vec<EventDefinition>,
    /// Physical carrier per native line. A line may have the native -1 sentinel.
    pub qudits_by_line: Vec<i64>,
}

impl EventTable {
    /// All events, with the root programs first and the definitions after them.
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// Root-program events, including the descendants of retained loops.
    pub fn root_events(&self) -> &[Event] {
        &self.events[..self.root_end]
    }

    /// Count each timed operation in a retained loop once per trip.
    pub(crate) fn root_operation_count(&self) -> usize {
        if self.layout == EventLayout::Flat {
            return self.root_end;
        }
        let mut count = 0usize;
        let mut loops = Vec::<(usize, usize, usize)>::new();
        for (index, event) in self.root_events().iter().enumerate() {
            while let Some(&(end, outer_count, trips)) = loops.last() {
                if end != index {
                    break;
                }
                count = outer_count.saturating_add(count.saturating_mul(trips));
                loops.pop();
            }
            if let EventKind::Loop { trips } = event.kind {
                let trips = usize::try_from(trips).unwrap_or_default();
                loops.push((event.subtree_end, count, trips));
                count = 0;
            } else {
                count = count.saturating_add(1);
            }
        }
        for (_, outer_count, trips) in loops.into_iter().rev() {
            count = outer_count.saturating_add(count.saturating_mul(trips));
        }
        count
    }
}

impl Module {
    /// Prepare an unscheduled copy with a new set of readout result waits.
    ///
    /// Pass an empty slice to number operations without imposing any waits.
    /// Schedule the returned copy to apply the constraints.
    pub fn with_result_waits(&self, waits: &[ReadoutResultWait]) -> Result<Self, Error> {
        let waits: Vec<_> = waits
            .iter()
            .map(|wait| {
                let (line_kind, qudit) = wait.line.native();
                sys::cqp_result_wait {
                    size: mem::size_of::<sys::cqp_result_wait>(),
                    readout_operation: wait.readout_operation,
                    line_kind,
                    qudit,
                    cycles: wait.cycles,
                }
            })
            .collect();
        let mut out = ptr::null_mut();
        // SAFETY: The module and wait records remain live through the call.
        // The output slot receives a separately owned handle on success.
        check_status(unsafe {
            sys::cqp_module_with_result_waits(
                self.raw.as_ptr(),
                waits.as_ptr(),
                waits.len(),
                &mut out,
            )
        })?;
        Self::from_raw(out, "prepare readout result waits")
    }

    /// Schedule this module in place with the selected native policy.
    pub fn schedule(&self, options: &ScheduleOptions<'_>) -> Result<(), Error> {
        let status = options.with_native(|raw_options| {
            // SAFETY: The module, options and policy are live for the call.
            unsafe { sys::cqp_module_schedule(self.raw.as_ptr(), raw_options) }
        })?;
        check_schedule_status(status)
    }

    pub(crate) fn schedule_owned(
        self,
        options: &ScheduleOptions<'_>,
        keep_placed: bool,
    ) -> Result<(Self, Option<Self>), Error> {
        options.with_native(|raw_options| {
            let mut module = mem::ManuallyDrop::new(self).raw.as_ptr();
            let mut placed = ptr::null_mut();
            let snapshot = if keep_placed {
                ptr::from_mut(&mut placed)
            } else {
                ptr::null_mut()
            };
            // SAFETY: The module is exclusively owned and the options and
            // policy stay live. On failure the call frees the consumed module.
            check_schedule_status(unsafe {
                sys::cqp_module_schedule_owned(&mut module, raw_options, snapshot)
            })?;
            let placed = ptr::NonNull::new(placed).map(|raw| Self { raw });
            Ok((Self::from_raw(module, "schedule owned module")?, placed))
        })?
    }

    pub(crate) fn swap_placed(
        &self,
        replacement: &Module,
        names: &[&str],
    ) -> Result<Option<Self>, Error> {
        let mut changed = ptr::null_mut();
        let mut swap = |pointers: &[*const std::ffi::c_char]| {
            // SAFETY: Both modules and every name remain live for the call.
            // The optional output slot receives a new module when timing matches.
            check_status(unsafe {
                sys::cqp_module_swap_placed(
                    self.raw.as_ptr(),
                    replacement.raw.as_ptr(),
                    pointers.as_ptr(),
                    pointers.len(),
                    &mut changed,
                )
            })
        };
        if let [name] = names {
            let name = c_string(name, "replacement definition name")?;
            swap(&[name.as_ptr()])?;
        } else {
            let names = names
                .iter()
                .map(|name| c_string(name, "replacement definition name"))
                .collect::<Result<Vec<_>, _>>()?;
            let pointers = names.iter().map(|name| name.as_ptr()).collect::<Vec<_>>();
            swap(&pointers)?;
        }
        if changed.is_null() {
            Ok(None)
        } else {
            Self::from_raw(changed, "swap placed calibration calls").map(Some)
        }
    }

    pub(crate) fn definition_from_kernel(
        &self,
        name: &str,
        returned_readouts: &[i64],
        length_defaults: &[(&str, i64)],
        schedule: &ScheduleOptions<'_>,
    ) -> Result<String, Error> {
        let name = c_string(name, "calibration name")?;
        let policy = c_string(schedule.policy, "schedule policy")?;
        let mut defaults = Vec::with_capacity(length_defaults.len());
        for &(name, cycles) in length_defaults {
            defaults.push((c_string(name, "calibration length name")?, cycles));
        }
        let rows: Vec<_> = defaults
            .iter()
            .map(|(name, cycles)| sys::cqp_calibration_length {
                size: mem::size_of::<sys::cqp_calibration_length>(),
                name: name.as_ptr(),
                cycles: *cycles,
            })
            .collect();
        let scheduling = sys::cqp_schedule_options {
            size: mem::size_of::<sys::cqp_schedule_options>(),
            policy: policy.as_ptr(),
            max_drives: schedule.max_drives,
            max_readouts: schedule.max_readouts,
            readout_latency: schedule.readout_latency,
            switch_penalty: schedule.switch_penalty,
        };
        let options = sys::cqp_kernel_definition_options {
            size: mem::size_of::<sys::cqp_kernel_definition_options>(),
            name: name.as_ptr(),
            returned_readouts: sys::cqp_span_i64 {
                size: mem::size_of::<sys::cqp_span_i64>(),
                data: returned_readouts.as_ptr(),
                count: returned_readouts.len(),
            },
            length_defaults: rows.as_ptr(),
            length_default_count: rows.len(),
            schedule: &scheduling,
        };
        let mut out = super::Buffer(sys::cqp_buffer {
            data: ptr::null_mut(),
            size: 0,
        });
        // SAFETY: The module, scheduling record, and all slices are live for
        // this call. The output owns a buffer containing the copied MLIR.
        check_status(unsafe {
            sys::cqp_definition_from_kernel(self.raw.as_ptr(), &options, &mut out.0)
        })?;
        std::str::from_utf8(out.bytes()?)
            .map(str::to_owned)
            .map_err(|_| Error::InvalidNativeOutput {
                operation: "write a calibration definition",
                reason: "definition MLIR is not UTF-8",
            })
    }

    /// Clone the module with the supplied positional argument values bound.
    pub fn bind_values(&self, values: &[f64]) -> Result<Self, Error> {
        let mut raw = ptr::null_mut();
        // SAFETY: The module and values remain live during the call. `raw`
        // is a writable output slot and receives ownership on success.
        let status = unsafe {
            sys::cqp_module_bind(self.raw.as_ptr(), values.as_ptr(), values.len(), &mut raw)
        };
        check_status(status)?;
        let raw = ptr::NonNull::new(raw).ok_or(Error::InvalidNativeOutput {
            operation: "bind module values",
            reason: "missing module handle",
        })?;
        Ok(Self { raw })
    }

    pub(crate) fn bind_and_schedule(
        &self,
        values: &[f64],
        options: &ScheduleOptions<'_>,
    ) -> Result<Self, Error> {
        let values = sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: values.as_ptr(),
            count: values.len(),
        };
        let mut out = ptr::null_mut();
        // SAFETY: The module, values and options borrow live inputs. On
        // success the writable output receives an independently owned module.
        let status = options.with_native(|raw_options| unsafe {
            sys::cqp_module_bind_and_schedule(self.raw.as_ptr(), values, raw_options, &mut out)
        })?;
        check_status(status)?;
        Self::from_raw(out, "bind and schedule module")
    }

    /// Bind numeric arguments and fold a copy before scheduling its durations.
    pub fn specialize(&self, floats: &[f64], integers: &[i64]) -> Result<Self, Error> {
        let real = sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: floats.as_ptr(),
            count: floats.len(),
        };
        let integer = sys::cqp_span_i64 {
            size: mem::size_of::<sys::cqp_span_i64>(),
            data: integers.as_ptr(),
            count: integers.len(),
        };
        let mut out = ptr::null_mut();
        // SAFETY: The module and both slices stay live through the call.
        // `out` points to a writable slot for the independently owned module.
        check_status(unsafe {
            sys::cqp_module_specialize(self.raw.as_ptr(), real, integer, &mut out)
        })?;
        Self::from_raw(out, "specialize module")
    }

    pub(crate) fn amplitude_argument(&self) -> Result<Option<(usize, usize)>, Error> {
        let mut index = -1;
        let mut uses = 0;
        // SAFETY: The module and writable outputs live through the call.
        check_status(unsafe {
            sys::cqp_module_amplitude_argument(self.raw.as_ptr(), &mut index, &mut uses)
        })?;
        Ok(usize::try_from(index).ok().map(|index| (index, uses)))
    }

    pub(crate) fn rebind_amplitude(
        &self,
        previous: f64,
        replacement: f64,
        expected_uses: usize,
    ) -> Result<Option<Self>, Error> {
        let mut out = ptr::null_mut();
        // SAFETY: The module and writable output slot live through the call.
        // A non-null result is an independently owned module.
        check_status(unsafe {
            sys::cqp_module_rebind_amplitude(
                self.raw.as_ptr(),
                previous,
                replacement,
                expected_uses,
                &mut out,
            )
        })?;
        Ok(ptr::NonNull::new(out).map(|raw| Self { raw }))
    }

    /// Place the runtime qudits on a copy, retaining its numeric arguments.
    pub(crate) fn place_qudits(
        &self,
        carriers: &[i64],
        drive_frequencies_hz: &[f64],
        readout_frequencies_hz: &[f64],
    ) -> Result<Self, Error> {
        let placement = qudit_placement(carriers, drive_frequencies_hz, readout_frequencies_hz);
        let mut out = ptr::null_mut();
        // SAFETY: The module and placement borrow live inputs for this call.
        // The native function writes an independently owned handle to out.
        check_status(unsafe {
            sys::cqp_module_place_qudits(self.raw.as_ptr(), &placement, &mut out)
        })?;
        Self::from_raw(out, "place module qudits")
    }

    pub(crate) fn place_qudits_owned(
        self,
        carriers: &[i64],
        drive_frequencies_hz: &[f64],
        readout_frequencies_hz: &[f64],
    ) -> Result<Self, Error> {
        let placement = qudit_placement(carriers, drive_frequencies_hz, readout_frequencies_hz);
        let mut module = mem::ManuallyDrop::new(self).raw.as_ptr();
        // SAFETY: The handle is exclusively owned and the placement borrows
        // live inputs. The native call returns ownership on success and frees
        // the handle on failure.
        check_status(unsafe { sys::cqp_module_place_qudits_owned(&mut module, &placement) })?;
        Self::from_raw(module, "place owned module qudits")
    }

    /// Bind runtime qudit slots and numeric arguments on a copy.
    /// Frequency tables are indexed by physical carrier ID. Missing readout
    /// entries use the corresponding drive frequency.
    pub fn specialize_placed(
        &self,
        floats: &[f64],
        integers: &[i64],
        carriers: &[i64],
        drive_frequencies_hz: &[f64],
        readout_frequencies_hz: &[f64],
    ) -> Result<Self, Error> {
        let real = sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: floats.as_ptr(),
            count: floats.len(),
        };
        let integer = sys::cqp_span_i64 {
            size: mem::size_of::<sys::cqp_span_i64>(),
            data: integers.as_ptr(),
            count: integers.len(),
        };
        let placement = qudit_placement(carriers, drive_frequencies_hz, readout_frequencies_hz);
        let mut out = ptr::null_mut();
        // SAFETY: The module, placement and slices stay live during the call.
        // The native function writes an independently owned handle to out.
        check_status(unsafe {
            sys::cqp_module_specialize_placed(
                self.raw.as_ptr(),
                real,
                integer,
                &placement,
                &mut out,
            )
        })?;
        Self::from_raw(out, "specialize placed module")
    }

    /// Copy the native event table. A negative limit retains loops. A
    /// nonnegative limit bounds expansion of a schedule containing loops.
    pub fn events(&self, inline_limit: i64) -> Result<EventTable, Error> {
        // SAFETY: This C record consists entirely of integer and nullable
        // raw pointer fields. Zero initializes the storage and all columns.
        let mut table: sys::cqp_event_table = unsafe { mem::zeroed() };
        table.size = mem::size_of::<sys::cqp_event_table>();
        // SAFETY: The module is live and the output is a writable, sized
        // record. Each non-empty returned column is inside the owned storage.
        let status = unsafe { sys::cqp_module_events(self.raw.as_ptr(), inline_limit, &mut table) };
        let storage = Buffer(table.storage);
        check_status(status)?;
        copy_event_table(&table, &storage)
    }

    pub(crate) fn root_operation_count(&self) -> Result<usize, Error> {
        let mut count = 0;
        let mut available = 0;
        // SAFETY: The module is live and both output pointers are writable.
        check_status(unsafe {
            sys::cqp_module_root_event_count(self.raw.as_ptr(), &mut count, &mut available)
        })?;
        if available == 0 {
            return Ok(self.events(-1)?.root_operation_count());
        }
        Ok(count)
    }
}

fn qudit_placement(
    carriers: &[i64],
    drive_frequencies_hz: &[f64],
    readout_frequencies_hz: &[f64],
) -> sys::cqp_qudit_placement {
    sys::cqp_qudit_placement {
        size: mem::size_of::<sys::cqp_qudit_placement>(),
        carriers: sys::cqp_span_i64 {
            size: mem::size_of::<sys::cqp_span_i64>(),
            data: carriers.as_ptr(),
            count: carriers.len(),
        },
        drive_frequencies_hz: sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: drive_frequencies_hz.as_ptr(),
            count: drive_frequencies_hz.len(),
        },
        readout_frequencies_hz: sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: readout_frequencies_hz.as_ptr(),
            count: readout_frequencies_hz.len(),
        },
    }
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: "read module events",
        reason,
    }
}

fn copy_event_table(raw: &sys::cqp_event_table, storage: &Buffer) -> Result<EventTable, Error> {
    const OPERATION: &str = "read module events";
    // The event codes are uint8_t macros in walk.h, which bindgen 0.72 does
    // not emit in the generated declarations.
    let layout = match raw.layout {
        0 => EventLayout::Flat,
        1 => EventLayout::Loops,
        2 => EventLayout::Calls,
        _ => return Err(invalid("unknown event layout")),
    };
    if raw.root_end > raw.count {
        return Err(invalid("root end outside the event table"));
    }
    let offset_count = raw
        .count
        .checked_add(1)
        .ok_or_else(|| invalid("invalid event count"))?;

    // SAFETY: The native header defines each column's element type and
    // length. The offset arrays have one extra entry, the terminal offset.
    let (
        nodes,
        ends,
        names,
        lines,
        qudits,
        starts,
        durations,
        presence,
        trips,
        shift_offsets,
        call_offsets,
        definitions,
        qudits_by_line,
        strings,
    ) = unsafe {
        (
            storage.column(raw.nodes, raw.count, OPERATION)?,
            storage.column(raw.subtree_ends, raw.count, OPERATION)?,
            storage.column(raw.names, raw.count, OPERATION)?,
            storage.column(raw.lines, raw.count, OPERATION)?,
            storage.column(raw.qudits, raw.count, OPERATION)?,
            storage.column(raw.starts, raw.count, OPERATION)?,
            storage.column(raw.durations, raw.count, OPERATION)?,
            storage.column(raw.present, raw.count, OPERATION)?,
            storage.column(raw.trips, raw.count, OPERATION)?,
            storage.column(raw.shift_offsets, offset_count, OPERATION)?,
            storage.column(raw.call_line_offsets, offset_count, OPERATION)?,
            storage.column(raw.definitions, raw.definition_count, OPERATION)?,
            storage.column(raw.qudits_by_line.data, raw.qudits_by_line.count, OPERATION)?,
            storage.table_strings(raw.strings, OPERATION)?,
        )
    };
    let shift_count = shift_offsets[offset_count - 1];
    let line_count = call_offsets[offset_count - 1];
    // SAFETY: The C header specifies the typed columns, with lengths from
    // the terminal offsets read from the same live event table above.
    let (shifts, shift_presence, call_lines) = unsafe {
        (
            storage.column(raw.shifts, shift_count, OPERATION)?,
            storage.column(raw.shift_present, shift_count, OPERATION)?,
            storage.column(raw.call_lines, line_count, OPERATION)?,
        )
    };
    let mut events = Vec::with_capacity(raw.count);
    for row in 0..raw.count {
        let subtree_end = ends[row];
        if subtree_end <= row || subtree_end > raw.count {
            return Err(invalid("invalid event subtree end"));
        }
        let shift_range = shift_offsets[row]..shift_offsets[row + 1];
        let row_shifts = shifts
            .get(shift_range.clone())
            .ok_or_else(|| invalid("invalid event shift range"))?;
        let row_shifts = row_shifts
            .iter()
            .zip(&shift_presence[shift_range])
            .map(|(&shift, &present)| (present != 0).then_some(shift))
            .collect();
        let present = presence[row];
        let kind = match nodes[row] {
            0 => EventKind::Timed {
                kind: strings.get(names[row])?.to_owned(),
                line: lines[row],
                qudit: (present & 1 != 0).then_some(qudits[row]),
                duration_cycles: (present & 4 != 0).then_some(durations[row]),
            },
            1 if names[row] == usize::MAX => EventKind::Loop { trips: trips[row] },
            2 => EventKind::Call {
                callee: strings.get(names[row])?.to_owned(),
                lines: call_lines
                    .get(call_offsets[row]..call_offsets[row + 1])
                    .ok_or_else(|| invalid("invalid call line range"))?
                    .to_vec(),
            },
            _ => return Err(invalid("invalid event node")),
        };
        events.push(Event {
            kind,
            start_cycles: (present & 2 != 0).then_some(starts[row]),
            shifts: row_shifts,
            subtree_end,
        });
    }

    let definitions = definitions
        .iter()
        .map(|definition| {
            if definition.begin < raw.root_end
                || definition.begin > definition.end
                || definition.end > raw.count
            {
                return Err(invalid("invalid definition range"));
            }
            Ok(EventDefinition {
                name: strings.get(definition.name)?.to_owned(),
                events: definition.begin..definition.end,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(EventTable {
        layout,
        root_end: raw.root_end,
        events,
        definitions,
        qudits_by_line: qudits_by_line.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_operation_count_handles_nested_and_empty_loops() {
        let event = |kind, subtree_end| Event {
            kind,
            start_cycles: None,
            shifts: Vec::new(),
            subtree_end,
        };
        let timed = || EventKind::Timed {
            kind: "drive".to_owned(),
            line: 0,
            qudit: Some(0),
            duration_cycles: Some(16),
        };
        let table = EventTable {
            layout: EventLayout::Loops,
            root_end: 8,
            definitions: Vec::new(),
            qudits_by_line: Vec::new(),
            events: vec![
                event(timed(), 1),
                event(EventKind::Loop { trips: 2 }, 5),
                event(EventKind::Loop { trips: 3 }, 4),
                event(timed(), 4),
                event(timed(), 5),
                event(EventKind::Loop { trips: 0 }, 7),
                event(timed(), 7),
                event(timed(), 8),
            ],
        };
        assert_eq!(table.root_operation_count(), 10);
    }
}
