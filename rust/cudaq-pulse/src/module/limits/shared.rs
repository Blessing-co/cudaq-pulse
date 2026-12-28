// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
};

use serde_json::Value;

use super::{ControllerLimitReport, Module, WaveformMemoryScope, ratio};
use crate::{
    Detail, Error, ErrorKind, Pulse, PulseKind, Site, SiteKind,
    compiler::waveform_samples,
    export::LineRole,
    system::{ControllerConfiguration, controller_ratio},
    target::line_carriers,
};

mod branches;

const MAX_WALKED_LOOP_COPIES: usize = 1 << 20;
const MAX_WALKED_SITES: usize = 1 << 22;

impl Module {
    pub(crate) fn check_shared_output_capacity(
        &self,
        configuration: ControllerConfiguration<'_>,
        clock_ghz: f64,
        own_carriers: bool,
    ) -> Result<ControllerLimitReport, Error> {
        let limits = configuration.as_dict();
        let max_frequencies = limits["max_frequencies_per_line"].as_u64();
        let memory = (WaveformMemoryScope::from_value(&limits["waveform_memory"])
            .unwrap_or_default()
            == WaveformMemoryScope::PerLine)
            .then(|| limits["waveform_memory_samples"].as_u64())
            .flatten();
        let mut report = empty_report();
        let outputs = SharedOutputs::new([(&limits, None)]);
        if outputs.lines.is_empty() {
            return Ok(report);
        }
        let groups = outputs.group_handles(self)?;
        if groups.order.is_empty() {
            return Ok(report);
        }
        let detail = self.summary_detail(true, true)?;
        let pulses = groups.pulses(&detail, outputs.lines.len());
        let expanded = groups.expand_branch_tones(self, &detail, &pulses)?;
        let tone_detail = expanded.as_ref().unwrap_or(&detail);
        let expanded_pulses = expanded
            .as_ref()
            .map(|detail| groups.pulses(detail, outputs.lines.len()));
        let [num, den] = if memory.is_some() {
            let controller_ghz = limits["clock_ghz"].as_f64().unwrap_or(clock_ghz);
            let rate = limits["sample_rate_ghz"].as_f64().unwrap_or(controller_ghz);
            controller_ratio(rate, controller_ghz).ok_or(Error::UnsupportedControllerReport(
                "shared waveform memory requires a sample rate with a controller-cycle ratio",
            ))?
        } else {
            [1, 1]
        };
        for (group, handles) in groups.order {
            let output = &outputs.lines[group];
            let label = &output.label;
            let pulses = &pulses[group];
            if handles > 1 {
                let active = expanded_pulses
                    .as_ref()
                    .map_or(pulses, |pulses| &pulses[group]);
                check_active_tones(&mut report, tone_detail, output, active, expanded.is_some())?;
            }
            if max_frequencies.is_none() && memory.is_none() {
                continue;
            }
            let stored: Vec<_> = pulses
                .iter()
                .copied()
                .filter(|pulse| pulse.start_cycles.is_some() && pulse.duration_cycles.is_some())
                .collect();
            if let Some(most) = max_frequencies {
                check_frequencies(&mut report, label, &stored, own_carriers, most);
            }
            if let Some(most) = memory {
                let used = waveform_samples(&detail, &stored, num, den)?;
                if used > most {
                    report.violations.push(format!(
                        "{label}: its waveforms take {used} samples; the controller's waveform memory holds {most} per line",
                    ));
                }
            }
        }
        report.violation_count = report.violations.len() as u64;
        Ok(report)
    }
}

fn empty_report() -> ControllerLimitReport {
    ControllerLimitReport {
        violation_count: 0,
        violations: Vec::new(),
        unresolved: Vec::new(),
        needs_summary: false,
    }
}

fn check_active_tones(
    report: &mut ControllerLimitReport,
    detail: &Detail,
    output: &SharedOutput,
    pulses: &[&Pulse],
    expanded: bool,
) -> Result<(), Error> {
    let rolled = !expanded && pulses.iter().any(|pulse| !pulse.iteration.is_empty());
    if rolled || !fixed_tone_timing(detail, pulses) {
        report
            .unresolved
            .push(format!("{}: concurrent tones", output.label));
        report.needs_summary |= rolled;
        return Ok(());
    }
    let mut played = Vec::with_capacity(pulses.len());
    let mut conditioned = false;
    for &pulse in pulses {
        if let Some((start, duration)) = pulse.start_cycles.zip(pulse.duration_cycles) {
            let end = start
                .checked_add(duration)
                .ok_or(Error::UnsupportedControllerReport(
                    "shared tone end overflows",
                ))?;
            conditioned |= !pulse.conditions.is_empty();
            played.push((start, end, pulse));
        }
    }
    played.sort_unstable_by_key(|&(start, _, pulse)| (start, pulse.index));
    let paths = conditioned.then(|| {
        played
            .iter()
            .map(|(_, _, pulse)| {
                pulse
                    .conditions
                    .iter()
                    .map(|condition| (condition.branch, condition.arm))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    });
    let mut active = BinaryHeap::<Reverse<(i64, usize)>>::new();
    let mut first = None;
    let mut count = 0;
    for (index, &(start, end, pulse)) in played.iter().enumerate() {
        while active.peek().is_some_and(|Reverse((end, _))| *end <= start) {
            active.pop();
        }
        if active.len() >= output.tones {
            let compatible = paths.as_ref().map(|paths| {
                branches::compatible_tones(
                    active.iter().map(|&Reverse((_, position))| position),
                    index,
                    paths,
                )
            });
            if compatible
                .as_ref()
                .is_some_and(|previous| previous.len() < output.tones)
            {
                active.push(Reverse((end, index)));
                continue;
            }
            count += 1;
            first.get_or_insert_with(|| {
                let previous = compatible.unwrap_or_else(|| {
                    let mut previous = active
                        .iter()
                        .map(|&Reverse((_, position))| position)
                        .collect::<Vec<_>>();
                    previous.sort_unstable();
                    previous
                });
                let tone_count = previous.len() + 1;
                let mut kinds = BTreeSet::new();
                let qudits = previous
                    .into_iter()
                    .map(|position| played[position].2)
                    .chain(std::iter::once(pulse))
                    .map(|pulse| {
                        kinds.insert(match pulse.kind {
                            PulseKind::Drive => "drives",
                            PulseKind::Probe => "probes",
                            PulseKind::Readout => "readouts",
                        });
                        pulse.qudit.unwrap_or(-1).to_string()
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                let kinds = kinds.into_iter().collect::<Vec<_>>().join(" and ");
                format!(
                    "{} plays {} tones at once from cycle {start} (the {kinds} of qudits {qudits})",
                    output.label, tone_count
                )
            });
        }
        active.push(Reverse((end, index)));
    }
    if let Some(first) = first {
        let again = match count - 1 {
            0 => String::new(),
            1 => ", and does so 1 more time".to_owned(),
            more => format!(", and does so {more} more times"),
        };
        report.violations.push(format!(
            "{first}{again}; it plays at most {} (max_concurrent_tones): play some after the others end (a sync of their lines between them), or raise its max_concurrent_tones",
            output.tones
        ));
    }
    Ok(())
}

fn fixed_tone_timing(detail: &Detail, pulses: &[&Pulse]) -> bool {
    pulses.iter().all(|pulse| {
        detail.event_segment(pulse.index) == Some(0)
            && pulse.start_cycles.is_some()
            && pulse.duration_cycles.is_some()
    })
}

fn check_frequencies(
    report: &mut ControllerLimitReport,
    label: &str,
    pulses: &[&Pulse],
    own_carriers: bool,
    most: u64,
) {
    let tones = pulses
        .iter()
        .filter_map(|pulse| {
            let hz = pulse.frequency_hz?;
            let carrier = if own_carriers { pulse.qudit } else { None };
            Some((carrier, if hz == 0.0 { 0 } else { hz.to_bits() }))
        })
        .collect::<BTreeSet<_>>()
        .len() as u64;
    if tones > most {
        report.violations.push(format!(
            "{label}: {tones} tone frequencies; the controller holds {most} per line",
        ));
    } else {
        let unknown = pulses
            .iter()
            .filter(|pulse| pulse.frequency_hz.is_none())
            .count() as u64;
        if tones.saturating_add(unknown) > most {
            report.unresolved.push(format!("{label}: tone frequencies"));
        }
    }
}

#[derive(Debug)]
struct SharedOutput {
    label: String,
    tones: usize,
}

#[derive(Debug)]
pub(super) struct SharedOutputs {
    lines: Vec<SharedOutput>,
    locations: BTreeMap<(bool, i64, usize), usize>,
}

struct SharedGroups {
    by_handle: Vec<Option<usize>>,
    order: Vec<(usize, usize)>,
}

impl SharedGroups {
    fn expand_branch_tones(
        &self,
        module: &Module,
        detail: &Detail,
        pulses: &[Vec<&Pulse>],
    ) -> Result<Option<Detail>, Error> {
        if !self.order.iter().any(|&(group, handles)| {
            handles > 1
                && pulses[group]
                    .iter()
                    .any(|pulse| !pulse.iteration.is_empty())
                && pulses[group]
                    .iter()
                    .any(|pulse| !pulse.conditions.is_empty())
                && fixed_tone_timing(detail, &pulses[group])
        }) {
            return Ok(None);
        }
        let sites = match module.site_tree() {
            Ok(tree) => tree.sites,
            Err(error) if error.kind() == ErrorKind::Unsupported => return Ok(None),
            Err(error) => return Err(error),
        };
        if !fits_walk_budget(&sites) {
            return Ok(None);
        }
        // The full native walk gives each execution of a branch its own ID,
        // while iterations inside an arm retain their enclosing branch's ID.
        match module.summary_detail(false, true) {
            Ok(detail) => Ok(Some(detail)),
            Err(error) if error.kind() == ErrorKind::Unsupported => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn pulses<'a>(&self, detail: &'a Detail, group_count: usize) -> Vec<Vec<&'a Pulse>> {
        let mut pulses = vec![Vec::new(); group_count];
        for pulse in &detail.pulses {
            if let Some(group) = pulse
                .line
                .and_then(|line| self.by_handle.get(line).copied().flatten())
            {
                pulses[group].push(pulse);
            }
        }
        pulses
    }
}

// The site tree includes the trips already visited by Python's summary walk,
// so the total here bounds its remaining copies from above.
fn fits_walk_budget(sites: &[Site]) -> bool {
    let mut loops = Vec::new();
    let mut iterations = 1_usize;
    let mut copies = 0_usize;
    let mut walked_sites = 0_usize;
    for (index, site) in sites.iter().enumerate() {
        while let Some(&(end, outer)) = loops.last()
            && end == index
        {
            iterations = outer;
            loops.pop();
        }
        if let SiteKind::Loop { trips, .. } = site.kind {
            let Ok(trips) = usize::try_from(trips) else {
                return false;
            };
            loops.push((site.subtree_end, iterations));
            iterations = iterations.saturating_mul(trips);
            copies = copies.saturating_add(iterations);
        } else {
            walked_sites = walked_sites.saturating_add(iterations);
        }
        if copies > MAX_WALKED_LOOP_COPIES || walked_sites > MAX_WALKED_SITES {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::{MAX_WALKED_LOOP_COPIES, Site, SiteKind, fits_walk_budget};

    fn loop_site(trips: usize, body: Range<usize>) -> Site {
        let subtree_end = body.end;
        Site {
            kind: SiteKind::Loop {
                trips: trips.try_into().unwrap(),
                body,
            },
            operation: "for".into(),
            number: None,
            line: None,
            tone: None,
            start_cycles: None,
            duration_cycles: None,
            shifts: Vec::new(),
            variable: false,
            subtree_end,
        }
    }

    #[test]
    fn full_walk_budget_includes_nested_loop_copies() {
        let limit = MAX_WALKED_LOOP_COPIES;
        assert!(fits_walk_budget(&[loop_site(limit, 1..1)]));
        assert!(!fits_walk_budget(&[loop_site(limit + 1, 1..1)]));
        assert!(fits_walk_budget(&[
            loop_site(2, 1..2),
            loop_site(limit / 2 - 1, 2..2)
        ]));
        assert!(!fits_walk_budget(&[
            loop_site(2, 1..2),
            loop_site(limit / 2, 2..2)
        ]));
        assert!(fits_walk_budget(&[
            loop_site(2, 1..2),
            loop_site(1, 2..2),
            loop_site(limit - 4, 3..3)
        ]));
    }
}

fn is_shared(line: &Value) -> bool {
    line["qudits"]
        .as_array()
        .is_some_and(|qudits| qudits.len() > 1)
        && line["broadcast"] != true
}

impl SharedOutputs {
    pub(super) fn for_target(controllers: &[Value]) -> Option<Self> {
        // Python reports a lone controller's own cycles when its clock differs
        // from the program clock. The native detail table uses program cycles.
        if let [controller] = controllers
            && ratio(&controller["clock_ratio"]) != Some([1, 1])
        {
            return None;
        }
        let several = controllers.len() > 1;
        let limits = controllers.iter().map(|controller| {
            let label = controller["name"].as_str().filter(|_| several);
            (&controller["limits"], label)
        });
        let any_shared = limits.clone().any(|(limits, _)| {
            ["drive_lines", "readout_lines"].into_iter().any(|field| {
                limits[field]
                    .as_array()
                    .is_some_and(|lines| lines.iter().any(is_shared))
            })
        });
        any_shared.then(|| Self::new(limits))
    }

    pub(super) fn configured_violations(&self, module: &Module) -> Result<Vec<String>, Error> {
        let groups = self.group_handles(module)?;
        if !groups.order.iter().any(|&(_, handles)| handles > 1) {
            return Ok(Vec::new());
        }
        let detail = module.summary_detail(true, true)?;
        let pulses = groups.pulses(&detail, self.lines.len());
        let expanded = groups.expand_branch_tones(module, &detail, &pulses)?;
        let detail = expanded.as_ref().unwrap_or(&detail);
        let pulses = expanded
            .as_ref()
            .map_or(pulses, |detail| groups.pulses(detail, self.lines.len()));
        let mut report = empty_report();
        for (group, handles) in groups.order {
            if handles > 1 {
                check_active_tones(
                    &mut report,
                    detail,
                    &self.lines[group],
                    &pulses[group],
                    expanded.is_some(),
                )?;
            }
        }
        Ok(report.violations)
    }

    fn group_handles(&self, module: &Module) -> Result<SharedGroups, Error> {
        let by_handle = module
            .allocated_lines()?
            .iter()
            .map(|line| {
                if line.role == LineRole::Coupling {
                    return None;
                }
                self.locations
                    .get(&(line.role == LineRole::Readout, line.qudits[0], line.place))
                    .copied()
            })
            .collect::<Vec<_>>();
        let mut handles = vec![0; self.lines.len()];
        let mut order = Vec::new();
        for &group in by_handle.iter().flatten() {
            if handles[group] == 0 {
                order.push(group);
            }
            handles[group] += 1;
        }
        let order = order
            .into_iter()
            .map(|group| (group, handles[group]))
            .collect();
        Ok(SharedGroups { by_handle, order })
    }

    fn new<'a>(limits: impl IntoIterator<Item = (&'a Value, Option<&'a str>)>) -> Self {
        let mut lines = Vec::new();
        let mut locations = BTreeMap::new();
        let mut places = BTreeMap::new();
        for (owner, (limits, label)) in limits.into_iter().enumerate() {
            let controller = label.map_or_else(|| format!("controllers[{owner}]"), str::to_owned);
            for (role, field, readout) in [
                ("drive", "drive_lines", false),
                ("readout", "readout_lines", true),
            ] {
                for (position, line) in limits[field].as_array().into_iter().flatten().enumerate() {
                    let mut qudits = line_carriers(line).collect::<Vec<_>>();
                    let shared = is_shared(line);
                    if shared {
                        qudits.sort_unstable();
                        let ranges = qudits
                            .chunk_by(|&left, &right| left.checked_add(1) == Some(right))
                            .map(|run| match run {
                                [only] => only.to_string(),
                                [first, .., last] => format!("{first}..{last}"),
                                [] => unreachable!("carrier ranges are nonempty"),
                            })
                            .collect::<Vec<_>>()
                            .join(", ");
                        let label = format!(
                            "the {role} line of qudits {ranges} ({controller}.{field}[{position}])"
                        );
                        let tones = line["max_concurrent_tones"]
                            .as_u64()
                            .and_then(|tones| usize::try_from(tones).ok())
                            .unwrap_or(1);
                        lines.push(SharedOutput { label, tones });
                    }
                    for qudit in qudits {
                        let place = places.entry((readout, qudit)).or_insert(0usize);
                        if shared {
                            locations.insert((readout, qudit, *place), lines.len() - 1);
                        }
                        *place += 1;
                    }
                }
            }
        }
        Self { lines, locations }
    }
}
