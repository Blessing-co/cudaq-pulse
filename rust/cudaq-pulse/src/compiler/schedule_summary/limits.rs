// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;

use serde::Serialize;

use super::{ConfiguredControllerLimitReport, LaneSummary, Target};
use crate::{
    Error, ErrorCode, ErrorKind,
    controller::{ControllerUsage, PulseLengthBound, PulseLengthViolation},
};

const CONTROLLER: &str = "controllers[0]";

/// The required or allowed value of a schedule resource.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum ScheduleLimitValue {
    /// A whole resource count.
    Count(u64),
    /// A signed number of clock cycles.
    Cycles(i64),
    /// A continuous resource value, such as amplitude.
    Scalar(f64),
}

/// Violations grouped by controller, limit, and schedule line.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[non_exhaustive]
pub struct ScheduleLimitViolation {
    /// Controller or control-system label named by the diagnostic.
    #[serde(rename = "where")]
    pub location: Option<String>,
    /// Name of the configuration field defining the limit.
    pub limit: Option<Cow<'static, str>>,
    /// Affected line in the scheduled module, when reported.
    pub line: Option<i64>,
    /// Number of violations represented by this row.
    pub count: u64,
    /// Most extreme required resource value in this group.
    pub value: Option<ScheduleLimitValue>,
    /// Configured bound that corresponds to the reported value.
    pub bound: Option<ScheduleLimitValue>,
    /// Unit of both the measured value and bound.
    pub unit: Option<Cow<'static, str>>,
    /// First offending cycle, when reported.
    pub cycle: Option<i64>,
}

impl ScheduleLimitViolation {
    fn numeric(
        location: &str,
        limit: &'static str,
        unit: &'static str,
        value: ScheduleLimitValue,
        bound: ScheduleLimitValue,
    ) -> Self {
        Self {
            location: Some(location.to_owned()),
            limit: Some(Cow::Borrowed(limit)),
            count: 1,
            value: Some(value),
            bound: Some(bound),
            unit: Some(Cow::Borrowed(unit)),
            line: None,
            cycle: None,
        }
    }

    /// Start with one violation and no location, limit, or measured values.
    /// Fill in the fields supplied by the controller before attaching the entry.
    pub const fn unclassified() -> Self {
        Self {
            location: None,
            limit: None,
            count: 1,
            value: None,
            bound: None,
            unit: None,
            line: None,
            cycle: None,
        }
    }

    fn pulse_length(
        controller: Option<&str>,
        limit: PulseLengthBound,
        line: i64,
        count: u64,
        duration: u64,
        cycle: i64,
    ) -> Self {
        use ScheduleLimitValue::Count;
        let mut row = Self::numeric(
            controller.unwrap_or(CONTROLLER),
            limit.limit_name(),
            "cycles",
            Count(duration),
            Count(limit.cycles()),
        );
        row.line = Some(line);
        row.cycle = Some(cycle);
        row.count = count;
        row
    }

    fn merge(&mut self, other: Self) {
        self.count = self.count.saturating_add(other.count);
        if let Some(cycle) = other.cycle {
            self.cycle = Some(self.cycle.map_or(cycle, |first| first.min(cycle)));
        }
        if let (Some(value), Some(bound)) = (other.value, other.bound)
            && self
                .value
                .zip(self.bound)
                .is_none_or(|(old, old_bound)| further_over(value, bound, old, old_bound))
        {
            self.value = Some(value);
            self.bound = Some(bound);
        }
    }
}

fn further_over(
    value: ScheduleLimitValue,
    bound: ScheduleLimitValue,
    current: ScheduleLimitValue,
    current_bound: ScheduleLimitValue,
) -> bool {
    use ScheduleLimitValue::{Count, Cycles, Scalar};

    match (value, bound, current, current_bound) {
        (Count(a), Count(b), Count(c), Count(d)) => a.abs_diff(b) > c.abs_diff(d),
        (Cycles(a), Cycles(b), Cycles(c), Cycles(d)) => a.abs_diff(b) > c.abs_diff(d),
        _ => {
            let scalar = |value| match value {
                Count(value) => value as f64,
                Cycles(value) => value as f64,
                Scalar(value) => value,
            };
            (scalar(value) - scalar(bound)).abs() > (scalar(current) - scalar(current_bound)).abs()
        }
    }
}

pub(in crate::compiler) fn exceeded(
    target: &Target,
    report: &ConfiguredControllerLimitReport,
    drive: LaneSummary,
    readout: LaneSummary,
) -> Vec<ScheduleLimitViolation> {
    let mut groups = LimitGroups::default();
    let mut index = 0;
    let mut samples = report.sampled_pulse_lengths.iter().peekable();
    while let Some(message) = report.violations.get(index) {
        if let Some(batch) = samples.peek()
            && batch.samples.start == index
        {
            for row in &batch.exceeded {
                groups.add(pulse_length_entry(row), None);
            }
            index = batch.samples.end;
            samples.next();
            continue;
        }
        groups.add_diagnostic(Some(target), message);
        index += 1;
    }
    for (lane, kind, limit) in [
        (drive, "drives", "max_concurrent_drives"),
        (readout, "readouts", "max_concurrent_readouts"),
    ] {
        if groups.0.iter().any(|(row, _)| {
            row.location.as_deref() == Some("control system") && row.limit.as_deref() == Some(limit)
        }) {
            continue;
        }
        if let (Some(peak), Some(most), Some(first)) =
            (lane.peak, lane.most, lane.first_violation_cycle)
        {
            use ScheduleLimitValue::Count;
            let mut row = ScheduleLimitViolation::numeric(
                "control system",
                limit,
                kind,
                Count(peak as u64),
                Count(most as u64),
            );
            row.cycle = Some(first);
            groups.add(row, None);
        }
    }
    groups.into_rows()
}

fn pulse_length_entry(row: &PulseLengthViolation) -> ScheduleLimitViolation {
    ScheduleLimitViolation::pulse_length(
        row.controller.as_deref(),
        row.bound,
        row.line,
        row.count,
        row.duration_cycles,
        row.first_cycle,
    )
}

pub(crate) fn error_entries(error: &Error) -> Vec<ScheduleLimitViolation> {
    let mut groups = LimitGroups::default();
    let messages = match error {
        Error::ControllerLimit { violations }
        | Error::ControlSystemLimit { violations }
        | Error::UnclockedAlignment { violations, .. }
        | Error::SummarizedControllerLimit { violations, .. }
        | Error::SummarizedPulseLengthLimits { violations, .. } => violations.as_slice(),
        Error::Compilation {
            error,
            code: ErrorCode::ControllerLimit,
        } => error.message.as_slice(),
        Error::Native(error) if error.kind() == ErrorKind::ControllerLimit => {
            error.message.as_slice()
        }
        _ => return Vec::new(),
    };
    for message in messages {
        groups.add_diagnostic(None, message);
    }
    match error {
        Error::SummarizedControllerLimit { minimum_pulses, .. } => {
            for row in &minimum_pulses.exceeded {
                groups.add(
                    ScheduleLimitViolation::pulse_length(
                        row.controller.as_deref(),
                        PulseLengthBound::Minimum(row.minimum_cycles),
                        row.line,
                        row.count,
                        row.shortest_cycles,
                        row.first_cycle,
                    ),
                    None,
                );
            }
        }
        Error::SummarizedPulseLengthLimits { pulses, .. } => {
            for row in &pulses.exceeded {
                groups.add(pulse_length_entry(row), None);
            }
        }
        _ => {}
    }
    groups.into_rows()
}

pub(in crate::compiler) fn usage_entries(
    usage: &ControllerUsage,
    messages: &[String],
) -> Result<Vec<ScheduleLimitViolation>, Error> {
    let mut numeric = usage.limits_exceeded()?.into_iter().peekable();
    let mut groups = LimitGroups::default();
    for message in messages {
        if let Some(entry) = numeric.next_if(|entry| {
            message.ends_with(&format!(": {:.0} {} over", entry.over(), entry.unit))
        }) {
            let mut row = ScheduleLimitViolation::unclassified();
            row.location = Some(entry.location);
            row.limit = Some(Cow::Owned(entry.limit));
            row.unit = Some(Cow::Owned(entry.unit));
            row.value = Some(ScheduleLimitValue::Scalar(entry.value));
            row.bound = Some(ScheduleLimitValue::Scalar(entry.most));
            groups.add(row, None);
        } else {
            groups.add_diagnostic(None, message);
        }
    }
    Ok(groups.into_rows())
}

#[derive(Default)]
struct LimitGroups<'a>(Vec<(ScheduleLimitViolation, Option<&'a str>)>);

impl<'a> LimitGroups<'a> {
    fn add_diagnostic(&mut self, target: Option<&Target>, message: &'a str) {
        let row = diagnostic_entry(target, message);
        // A clock diagnostic can identify its line by a label absent from the public row.
        let name = if row.limit.as_deref() == Some("clock_ghz") && row.line.is_none() {
            message
                .split_once(" moves in timesteps of ")
                .and_then(|(line, _)| line.rsplit_once("line "))
                .map(|(_, name)| name)
        } else {
            None
        };
        self.add(row, name);
    }

    fn add(&mut self, row: ScheduleLimitViolation, name: Option<&'a str>) {
        if let Some((group, _)) = self.0.iter_mut().find(|(group, label)| {
            group.location == row.location
                && group.limit == row.limit
                && group.line == row.line
                && *label == name
        }) {
            group.merge(row);
        } else {
            self.0.push((row, name));
        }
    }

    fn into_rows(self) -> Vec<ScheduleLimitViolation> {
        self.0.into_iter().map(|(row, _)| row).collect()
    }
}

fn diagnostic_entry(target: Option<&Target>, message: &str) -> ScheduleLimitViolation {
    // A split program's textual diagnostics identify its piece before its controller.
    let message = message
        .strip_prefix("program ")
        .and_then(|text| text.split_once(": "))
        .filter(|(index, _)| index.parse::<usize>().is_ok())
        .map_or(message, |(_, text)| text);
    let controllers =
        target.and_then(|target| target.export_control_system()["controllers"].as_array());
    let by_name = controllers
        .into_iter()
        .flatten()
        .filter_map(|controller| controller["name"].as_str())
        .find_map(|name| {
            let suffix = message.strip_prefix(name)?.strip_prefix(": ")?;
            Some((name, suffix))
        });
    if let Some((location, body)) = by_name
        && let Some(row) = read_entry(Some(location), body)
    {
        return row;
    }
    if let Some(controller) = message.strip_prefix("controllers[")
        && let Some((index, suffix)) = controller.split_once(']')
        && index.parse::<usize>().is_ok()
    {
        let label_end = "controllers[".len() + index.len() + 1;
        if let Some(body) = suffix.strip_prefix(": ")
            && let Some(row) = read_entry(Some(&message[..label_end]), body)
        {
            return row;
        }
        if suffix.starts_with(" (") {
            for (end, _) in suffix.rmatch_indices("): ") {
                let cut = label_end + end + 1;
                if let Some(row) = read_entry(Some(&message[..cut]), &message[cut + 2..]) {
                    return row;
                }
            }
        }
    }
    read_entry(None, message).unwrap_or_else(ScheduleLimitViolation::unclassified)
}

fn read_entry(label: Option<&str>, message: &str) -> Option<ScheduleLimitViolation> {
    let location = label.unwrap_or(CONTROLLER);
    if let Some(row) = capability_entry(location, message)
        .or_else(|| link_entry(message))
        .or_else(|| lane_entry(message))
        .or_else(|| runtime_clock_entry(location, message))
        .or_else(|| off_grid_entry(label, message))
    {
        return Some(row);
    }
    let (line, message) = if let Some(message) = message.strip_prefix("line ") {
        let (label, body) = message.split_once(": ")?;
        (Some(label.split_whitespace().next()?.parse().ok()?), body)
    } else {
        (None, message)
    };
    if let Some(row) = read_schedule_timing_entry(location, line, message) {
        return Some(row);
    }
    if let Some((readout, free)) = message.split_once(" starts before the detector is free at ") {
        use ScheduleLimitValue::Cycles;
        let start = readout.rsplit_once(" at ")?.1.parse().ok()?;
        let free = free.split_whitespace().next()?.parse().ok()?;
        let mut row = ScheduleLimitViolation::numeric(
            location,
            "detector_recovery_cycles",
            "cycles",
            Cycles(start),
            Cycles(free),
        );
        row.cycle = Some(start);
        return Some(row);
    }
    let (measured, configured) = message.split_once("; ")?;
    if let Some(row) = shared_tone_entry(measured, configured) {
        return Some(row);
    }
    if let Some((label, measured)) = measured.rsplit_once(": ")
        && let Some(owner) = shared_line_owner(label)
        && let Some(row) = numeric_entry(owner, measured, configured)
    {
        return Some(row);
    }
    let mut row = numeric_entry(location, measured, configured)
        .or_else(|| line.and_then(|_| line_output_entry(location, measured, configured)))?;
    row.line = line;
    Some(row)
}

fn lane_entry(message: &str) -> Option<ScheduleLimitViolation> {
    use ScheduleLimitValue::Count;

    let (played, configured) = message.split_once("; the control system plays at most ")?;
    let (head, lead) = played.split_once(" at once ")?;
    let (count, kind) = head.split_once(' ')?;
    let (limit, unit) = match kind {
        "drives play" | "drives can play" => ("max_concurrent_drives", "drives"),
        "readouts play" | "readouts can play" => ("max_concurrent_readouts", "readouts"),
        _ => return None,
    };
    let lead = lead
        .strip_prefix("from cycle ")
        .or_else(|| lead.strip_prefix("at cycle "))?;
    let cycle = lead.split([',', ':', ' ']).next()?.parse().ok()?;
    let observed = lead
        .split_once(", and up to ")
        .and_then(|(_, peak)| first_integer(peak))
        .unwrap_or(0)
        .max(count.parse().ok()?);
    let (bound, setting) = configured.split_once(" (")?;
    if setting.split_once(')')?.0 != limit {
        return None;
    }
    let mut row = ScheduleLimitViolation::numeric(
        "control system",
        limit,
        unit,
        Count(observed),
        Count(bound.parse().ok()?),
    );
    row.cycle = Some(cycle);
    Some(row)
}

fn off_grid_entry(label: Option<&str>, message: &str) -> Option<ScheduleLimitViolation> {
    use ScheduleLimitValue::Cycles;

    let (line, rest) = message
        .strip_prefix("line ")?
        .split_once(" moves in timesteps of ")?;
    let (bound, problem) = rest.split_once(" cycles; ")?;
    let mut row = ScheduleLimitViolation::unclassified();
    row.bound = Some(Cycles(bound.parse().ok()?));
    row.unit = Some(Cow::Borrowed("cycles"));
    if let Some((line, _)) = line.split_once(" (coupling of ") {
        row.location = Some(label.unwrap_or(CONTROLLER).to_owned());
        row.line = Some(line.parse().ok()?);
        row.limit = Some(Cow::Borrowed("cycles_per_timestep"));
    } else {
        row.location = label.map(str::to_owned);
        row.limit = Some(Cow::Borrowed("clock_ghz"));
    }

    if let Some((length, event)) =
        problem.split_once(" cycles isn't a whole number of timesteps (the ")
    {
        let (_, timing) = event.rsplit_once(" at cycle ")?;
        let (cycle, _) = timing.split_once(';')?;
        row.value = Some(Cycles(length.parse().ok()?));
        row.cycle = Some(cycle.parse().ok()?);
    } else {
        let (_, timing) = problem.split_once(" starts at cycle ")?;
        let (cycle, _) = timing.split_once(',')?;
        let cycle = cycle.parse().ok()?;
        row.cycle = Some(cycle);
        if row.line.is_none() {
            row.value = Some(Cycles(cycle));
        }
    }
    Some(row)
}

fn runtime_clock_entry(location: &str, message: &str) -> Option<ScheduleLimitViolation> {
    let (_, rule) = message.strip_prefix("line ")?.split_once(", on ")?;
    let (clock, body) = rule.rsplit_once(" GHz: ")?;
    let (owner, _) = clock.rsplit_once(" at ")?;
    let owner = owner
        .strip_prefix("controllers[")
        .and_then(|label| label.split_once(']'))
        .filter(|(index, suffix)| {
            index.parse::<usize>().is_ok()
                && (suffix.is_empty() || suffix.starts_with(" (") && suffix.ends_with(')'))
        })
        .map_or(location, |_| owner);
    if let Some((_, outcomes)) = body.split_once(", computed at run time, of ") {
        let (actual, bound) = outcomes.split_once("line's timesteps of ")?;
        let first = actual.split([',', ' ']).next()?;
        let (bound, _) = bound.split_once(" cycles")?;
        return Some(ScheduleLimitViolation::numeric(
            owner,
            "clock_ghz",
            "cycles",
            diagnostic_number(first)?,
            diagnostic_number(bound)?,
        ));
    }
    if body.contains(" waveform whose operand ") && body.contains(" is computed at run time") {
        let mut row = ScheduleLimitViolation::unclassified();
        row.location = Some(owner.to_owned());
        row.limit = Some(Cow::Borrowed("clock_ghz"));
        row.unit = Some(Cow::Borrowed(""));
        return Some(row);
    }
    None
}

fn capability_entry(location: &str, message: &str) -> Option<ScheduleLimitViolation> {
    let mut row = ScheduleLimitViolation::unclassified();
    let (location, limit) = if let Some((head, _)) = message
        .split_once(" is on no controller")
        .or_else(|| message.split_once(" is not on the one Controller"))
    {
        let (line, role) = head.strip_prefix("line ")?.split_once(" (the ")?;
        let (role, qudit) = role.split_once(" line of qudit ")?;
        if !qudit.ends_with(')') {
            return None;
        }
        row.line = Some(line.parse().ok()?);
        ("control system", Cow::Owned(format!("{role}_lines")))
    } else if let Some((line, _)) = message.split_once(" is the drive line of run-time qudit ") {
        row.line = Some(line.strip_prefix("line ")?.parse().ok()?);
        ("control system", Cow::Borrowed("broadcast"))
    } else if let Some((event, requirement)) = message.split_once(" needs '")
        && event.starts_with("the ")
        && requirement.contains("', which ")
    {
        row.line = event
            .split_once(" on line ")
            .and_then(|(_, rest)| rest.split_once(" (qudit ")?.0.parse().ok());
        row.cycle = event
            .rsplit_once(" at cycle ")
            .and_then(|(_, cycle)| cycle.parse().ok());
        (location, Cow::Borrowed("supports"))
    } else if let Some((function, rule)) = message.split_once(" is not fixed-cost, which ")
        && rule.contains(" runs only: ")
    {
        (function, Cow::Borrowed("fixed_cost_only"))
    } else if let Some((function, rule)) = message.split_once(" uses ")
        && let Some((_, platform)) = rule.split_once("), which ")
        && platform.contains(" does not support")
    {
        (function, Cow::Borrowed("unsupported"))
    } else {
        return None;
    };
    row.location = Some(location.to_owned());
    row.limit = Some(limit);
    row.unit = Some(Cow::Borrowed(""));
    Some(row)
}

fn link_entry(message: &str) -> Option<ScheduleLimitViolation> {
    use ScheduleLimitValue::Count;

    let (_, tail) = message.split_once(" over link ")?;
    let quote = tail
        .chars()
        .next()
        .filter(|quote| matches!(quote, '\'' | '"'))?;
    let (link, rest) = tail[1..].split_once(quote)?;
    let location = format!("link {quote}{link}{quote}");
    if let Some((controllers, _)) = rest
        .strip_prefix(", which has one instance per controller, is on ")
        .and_then(|rest| rest.split_once("; a call over it runs on one controller's instance"))
    {
        let count = controllers
            .split(", ")
            .filter(|controller| controller.starts_with("controllers["))
            .count() as u64;
        return Some(ScheduleLimitViolation::numeric(
            &location,
            "per_controller",
            "controllers",
            Count(count),
            Count(1),
        ));
    }
    if rest.contains(", which the link does not reach") {
        let mut row = ScheduleLimitViolation::unclassified();
        row.location = Some(location);
        row.limit = Some(Cow::Borrowed("controllers"));
        row.unit = Some(Cow::Borrowed(""));
        return Some(row);
    }
    None
}

fn shared_line_owner(label: &str) -> Option<&str> {
    let start = label.rfind(" (controllers[")? + 2;
    let (owner, field) = label[start..].strip_suffix(')')?.rsplit_once('.')?;
    let (name, index) = field.strip_suffix(']')?.rsplit_once('[')?;
    if name.is_empty()
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return None;
    }
    index.parse::<usize>().ok()?;
    Some(owner)
}

fn shared_tone_entry(measured: &str, configured: &str) -> Option<ScheduleLimitViolation> {
    use ScheduleLimitValue::Count;

    let bound = configured
        .strip_prefix("it plays at most ")?
        .split_once(" (max_concurrent_tones)")?
        .0
        .parse()
        .ok()?;
    let (head, start) = measured.split_once(" tones at once from cycle ")?;
    let (line, count) = head
        .rsplit_once(" plays ")
        .or_else(|| head.rsplit_once(" can play "))?;
    let cycle = start.split([' ', ',']).next()?.parse().ok()?;
    let peak = measured
        .split_once(", and up to ")
        .and_then(|(_, peak)| first_integer(peak))
        .unwrap_or(0)
        .max(count.parse().ok()?);
    let owner = shared_line_owner(line);
    let mut row = ScheduleLimitViolation::numeric(
        owner.unwrap_or_default(),
        "max_concurrent_tones",
        "tones",
        Count(peak),
        Count(bound),
    );
    if owner.is_none() {
        row.location = None;
    }
    row.cycle = Some(cycle);
    Some(row)
}

fn line_output_entry(
    location: &str,
    measured: &str,
    configured: &str,
) -> Option<ScheduleLimitViolation> {
    use ScheduleLimitValue::Scalar;

    let (bound, setting) = configured.split_once(" (")?;
    let (limit, unit, value) = if setting.ends_with(".max_slew_per_ns)") {
        let change = measured.split_once(" changes by ").map(|(_, value)| value);
        ("max_slew_per_ns", "per ns", change)
    } else if setting.starts_with("CouplingLine") && setting.contains(".max_volts; ") {
        ("max_volts", "V", Some(measured.split_once(" reaches ")?.1))
    } else if setting.ends_with(".max_volts_per_ns)") {
        (
            "max_volts_per_ns",
            "V per ns",
            Some(measured.split_once(" changes by ")?.1),
        )
    } else if setting.contains(".max_frequency_offset_hz)") {
        let offset = measured
            .split_once(" Hz, ")
            .and_then(|(_, offset)| offset.split_once(" Hz from "))
            .map(|(offset, _)| offset);
        ("max_frequency_offset_hz", "Hz", offset)
    } else {
        return None;
    };
    let bound = bound
        .strip_prefix("the line drives at most ")
        .or_else(|| bound.strip_prefix("the line plays at most "))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let cycle = measured
        .split_once(" at ")?
        .1
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let mut row = ScheduleLimitViolation::unclassified();
    row.location = Some(location.to_owned());
    row.limit = Some(Cow::Borrowed(limit));
    row.value = value
        .and_then(|value| value.split_whitespace().next())
        .and_then(|value| value.parse().ok())
        .map(Scalar);
    row.bound = Some(Scalar(bound));
    row.unit = Some(Cow::Borrowed(unit));
    row.cycle = Some(cycle);
    Some(row)
}

fn numeric_entry(
    location: &str,
    measured: &str,
    configured: &str,
) -> Option<ScheduleLimitViolation> {
    use ScheduleLimitValue::{Count, Cycles, Scalar};

    let count = |limit, unit, value: &str, bound: &str| {
        Some(ScheduleLimitViolation::numeric(
            location,
            limit,
            unit,
            Count(first_integer(value)?),
            Count(first_integer(bound)?),
        ))
    };
    if let Some((value, context)) = measured.split_once(" instructions")
        && matches!(context, "" | ", a rolled loop's body counted once")
        && let Some(bound) = configured.strip_prefix("the controller holds at most ")
    {
        return count("max_instructions", "instructions", value, bound);
    }
    let timed = |limit, cycle, value, bound| {
        let mut row = ScheduleLimitViolation::numeric(
            location,
            limit,
            "cycles",
            Cycles(value),
            Cycles(bound),
        );
        row.cycle = Some(cycle);
        row
    };
    if let Some((value, _)) = measured.split_once(" drives and readouts") {
        let bound = configured
            .strip_prefix("the controller holds at most ")
            .or_else(|| configured.strip_prefix("the controller plays at most "))?;
        return count("max_pulses", "pulses", value, bound);
    }
    if let Some(value) = measured.strip_suffix(" tone frequencies") {
        let bound = configured
            .strip_prefix("the controller holds ")?
            .strip_suffix(" per line")?;
        return count("max_frequencies_per_line", "tones", value, bound);
    }
    if let Some(value) = measured
        .strip_prefix("its waveforms take ")
        .and_then(|value| value.strip_suffix(" samples"))
    {
        let (_, bound) = configured.split_once("waveform memory holds ")?;
        return count("waveform_memory_samples", "samples", value, bound);
    }
    if let Some((pulse, value)) = measured.split_once(" lasts ") {
        let configured = configured
            .strip_prefix("the controller plays none ")
            .or_else(|| configured.strip_prefix("the line plays none "))?;
        let (limit, bound) = if let Some(bound) = configured.strip_prefix("shorter than ") {
            ("min_pulse_cycles", bound)
        } else {
            ("max_pulse_cycles", configured.strip_prefix("longer than ")?)
        };
        let cycle = pulse.rsplit_once(" at ")?.1.parse().ok()?;
        let mut row = count(limit, "cycles", value, bound)?;
        row.cycle = Some(cycle);
        return Some(row);
    }
    if let Some((pulse, amplitude)) = measured.split_once(" peaks at amplitude ") {
        let bound = configured.strip_prefix("the controller plays at most ")?;
        let mut row = ScheduleLimitViolation::numeric(
            location,
            "max_amplitude",
            "amplitude",
            Scalar(amplitude.parse().ok()?),
            Scalar(bound.split_whitespace().next()?.parse().ok()?),
        );
        row.cycle = Some(pulse.rsplit_once(" at ")?.1.parse().ok()?);
        return Some(row);
    }
    if let Some((pulse, history)) = measured.split_once(" starts ") {
        let (distance, earlier) = history.split_once(" cycles after the ")?;
        let distance = earlier
            .split_once(" at ")
            .and_then(|(_, timing)| timing.split_once(", and "))
            .filter(|(timing, _)| {
                timing.contains(" with the waits of run-time length at their lowest lengths")
            })
            .map_or(distance, |(_, later)| {
                later.split_whitespace().next().unwrap_or(distance)
            });
        let (_, bound) = configured
            .strip_prefix("the controller needs exactly ")?
            .split_once(" or at least ")?;
        return Some(timed(
            "min_idle_cycles",
            pulse.rsplit_once(" at ")?.1.parse().ok()?,
            distance.parse().ok()?,
            i64::try_from(first_integer(bound)?).ok()?,
        ));
    }
    if let Some((pulse, readout)) = measured.split_once(" depends on the ") {
        let start: i64 = pulse.rsplit_once(" at ")?.1.parse().ok()?;
        let end = readout.rsplit_once(" ending at ")?.1.parse().ok()?;
        let bound = configured
            .strip_prefix("the controller needs ")?
            .split_once(" cycles of feedback latency")?
            .0
            .parse()
            .ok()?;
        return Some(timed(
            "feedback_latency_cycles",
            start,
            start.checked_sub(end)?,
            bound,
        ));
    }
    None
}

fn read_schedule_timing_entry(
    location: &str,
    line: Option<i64>,
    message: &str,
) -> Option<ScheduleLimitViolation> {
    use ScheduleLimitValue::Cycles;

    let (limit, unit, line, cycle, values) = if let Some((pulse, rates)) =
        message.split_once(" plays samples made for ")
    {
        let (actual, allowed) = rates.split_once(" GHz, and the controller's lines play ")?;
        (
            "sample_rate_ghz",
            "GHz",
            Some(line?),
            pulse.rsplit_once(" at ")?.1.parse().ok()?,
            Some((
                diagnostic_number(actual)?,
                diagnostic_number(allowed.strip_suffix(" GHz")?)?,
            )),
        )
    } else if let Some((pulse, call)) = message.split_once(" plays while the call to ") {
        let cycle = pulse.rsplit_once(" at ")?.1.parse().ok()?;
        let (_, answer) = call.split_once(" is out, until its answer is due at ")?;
        let (answer, _) = answer.split_once("; the controller blocks on calls")?;
        (
            "blocks_on_calls",
            "cycles",
            Some(line?),
            cycle,
            Some((Cycles(cycle), Cycles(answer.parse().ok()?))),
        )
    } else if let Some((wait, _)) =
        message.split_once(" has a timeout; the controller cannot stop waiting")
    {
        let cycle = wait
            .strip_prefix("the wait for ")?
            .rsplit_once(" at ")?
            .1
            .parse()
            .ok()?;
        ("supports_timeouts", "", None, cycle, None)
    } else if let Some((pulse, distance)) = message.split_once(" updates its tone ") {
        let pulse = pulse.strip_prefix("update bus ")?.split_once(": the ")?.1;
        let (_, location) = pulse.rsplit_once(" on line ")?;
        let (line, cycle) = location.split_once(" at ")?;
        let (actual, earlier) = distance.split_once(" cycles after the ")?;
        let (_, bound) = earlier.split_once("; the bus carries one update per ")?;
        let (bound, _) = bound.split_once(" cycles (Controller.update_buses)")?;
        (
            "update_buses",
            "cycles",
            Some(line.parse().ok()?),
            cycle.parse().ok()?,
            Some((Cycles(actual.parse().ok()?), Cycles(bound.parse().ok()?))),
        )
    } else if let Some((pulse, outcome)) = message.split_once(", whose outcome reaches it ") {
        let (pulse, end) = pulse.rsplit_once(" ending at ")?;
        let end = end.parse().ok()?;
        let (_, arrival) = outcome.split_once(" cycles later, at ")?;
        let (arrival, _) = arrival.split_once(" (")?;
        let arrival: i64 = arrival.parse().ok()?;
        let (line, timing) = pulse.split_once(" on line ")?.1.split_once(" at ")?;
        let cycle: i64 = timing.split_whitespace().next()?.parse().ok()?;
        (
            "feedback_latency_cycles",
            "cycles",
            Some(line.parse().ok()?),
            cycle,
            Some((
                Cycles(cycle.checked_sub(end)?),
                Cycles(arrival.checked_sub(end)?),
            )),
        )
    } else {
        let (sync, body) = message
            .strip_prefix("the sync at ")?
            .split_once(" lines up ")?;
        let (_, difference) = body.split_once(", but they land within ")?;
        let (value, difference) = difference.split_once(" of its cycles of where ")?;
        let (_, bound) = difference.split_once(", more than its alignment_tolerance_cycles of ")?;
        let (bound, _) = bound.split_once(';')?;
        (
            "alignment_tolerance_cycles",
            "cycles",
            None,
            sync.parse().ok()?,
            Some((diagnostic_number(value)?, diagnostic_number(bound)?)),
        )
    };
    let mut row = ScheduleLimitViolation::unclassified();
    row.location = Some(location.to_owned());
    row.limit = Some(Cow::Borrowed(limit));
    row.unit = Some(Cow::Borrowed(unit));
    row.line = line;
    row.cycle = Some(cycle);
    if let Some((value, bound)) = values {
        row.value = Some(value);
        row.bound = Some(bound);
    }
    Some(row)
}

fn diagnostic_number(text: &str) -> Option<ScheduleLimitValue> {
    if let Ok(cycles) = text.parse() {
        return Some(ScheduleLimitValue::Cycles(cycles));
    }
    text.parse().ok().map(ScheduleLimitValue::Scalar)
}

fn first_integer(text: &str) -> Option<u64> {
    let end = text
        .find(|character: char| !character.is_ascii_digit())
        .unwrap_or(text.len());
    text[..end].parse().ok()
}
