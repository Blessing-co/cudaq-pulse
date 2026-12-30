// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use num_bigint::BigUint;
use serde_json::Value;

use crate::{
    Error, Module, Scheduled,
    export::LineRole,
    module::{InstructionEvent, InstructionKind},
};

pub(super) fn configured(limits: &Value) -> bool {
    !limits["max_instructions"].is_null()
}

pub(crate) fn check_total_instructions(
    module: &Module,
    most: u64,
    runs_loops: bool,
) -> Result<Option<String>, Error> {
    if most == 0 {
        return Err(Error::UnsupportedControllerReport(
            "Controller.max_instructions must be a positive integer",
        ));
    }
    let events = module.instruction_events()?;
    Ok(violation(&events, |_| true, false, runs_loops, most.into()))
}

pub(super) fn violations(scheduled: &Scheduled) -> Result<Vec<String>, Error> {
    let control = scheduled.target().export_control_system();
    let controllers = control["controllers"]
        .as_array()
        .map_or(&[][..], Vec::as_slice);
    if !controllers.iter().any(|row| configured(&row["limits"])) {
        return Ok(Vec::new());
    }

    let events = scheduled.module.instruction_events()?;
    let participants = (controllers.len() > 1)
        .then(|| participants(scheduled, &events, control, controllers))
        .transpose()?;
    let mut violations = Vec::new();
    for (index, controller) in controllers.iter().enumerate() {
        let limits = &controller["limits"];
        if !configured(limits) {
            continue;
        }
        let most = limits["max_instructions"]
            .as_number()
            .and_then(|number| number.as_str().parse::<BigUint>().ok())
            .filter(|count| *count != BigUint::ZERO)
            .ok_or(Error::UnsupportedControllerReport(
                "Controller.max_instructions must be a positive integer",
            ))?;
        let runs_loops = limits["supports"]
            .as_array()
            .is_none_or(|kinds| kinds.iter().any(|kind| kind.as_str() == Some("loop")));
        let selected = |event: usize| {
            participants
                .as_ref()
                .is_none_or(|owners| owners[event].contains(&index))
        };
        if let Some(message) =
            violation(&events, selected, participants.is_some(), runs_loops, most)
        {
            if participants.is_some() {
                let name = controller["name"]
                    .as_str()
                    .map_or_else(|| format!("controllers[{index}]"), str::to_owned);
                violations.push(format!("{name}: {message}"));
            } else {
                violations.push(message);
            }
        }
    }
    Ok(violations)
}

type Owners = BTreeSet<usize>;

fn participants(
    scheduled: &Scheduled,
    events: &[InstructionEvent],
    control: &Value,
    controllers: &[Value],
) -> Result<Vec<Owners>, Error> {
    let lines = scheduled.lines()?;
    let used: Owners = lines.iter().filter_map(|line| line.controller).collect();
    let line_owner = |index: usize| lines.get(index).and_then(|line| line.controller);
    let mut takers = BTreeMap::<usize, Owners>::new();
    for event in events {
        if let InstructionKind::Line { line, answers } = &event.kind
            && let Some(line) = lines.get(*line)
            && line.role != LineRole::Coupling
            && let Some(owner) = line.controller
        {
            for &answer in answers {
                takers.entry(answer).or_default().insert(owner);
            }
        }
    }
    let line_for = |index: usize| match &events.get(index)?.kind {
        InstructionKind::Line { line, .. } => line_owner(*line),
        _ => None,
    };
    Ok(events
        .iter()
        .enumerate()
        .map(|(index, event)| match &event.kind {
            InstructionKind::Line { line, .. } => {
                // The controller check treats coupling as an event shared
                // by the participating controllers, like tone updates.
                if lines
                    .get(*line)
                    .is_some_and(|line| line.role == LineRole::Coupling)
                {
                    used.clone()
                } else {
                    line_owner(*line).into_iter().collect()
                }
            }
            InstructionKind::Sync(joined) => {
                joined.iter().filter_map(|&line| line_owner(line)).collect()
            }
            InstructionKind::Submit {
                link,
                instance,
                measurements,
            } => match instance {
                Some(owner) => Owners::from([*owner]),
                None => call_owners(
                    *link,
                    measurements
                        .iter()
                        .filter_map(|&event| line_for(event))
                        .collect(),
                    &used,
                    control,
                    controllers,
                ),
            },
            InstructionKind::Answer { link, instance } => match instance {
                Some(owner) => Owners::from([*owner]),
                None => call_owners(
                    *link,
                    takers.remove(&index).unwrap_or_default(),
                    &used,
                    control,
                    controllers,
                ),
            },
            InstructionKind::Global { .. } => used.clone(),
            InstructionKind::Loop { .. } => Owners::new(),
        })
        .collect())
}

fn call_owners(
    link: i64,
    known: Owners,
    used: &Owners,
    control: &Value,
    controllers: &[Value],
) -> Owners {
    if !known.is_empty() {
        return known;
    }
    let record = control["links"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|row| row["id"].as_i64() == Some(link))
        .unwrap_or(&Value::Null);
    if !used.is_empty() && record["per_controller"] != true {
        return used.clone();
    }
    let name = record["name"].as_str();
    let home = controllers
        .iter()
        .position(|controller| {
            controller["limits"]["processors"]
                .as_array()
                .into_iter()
                .flatten()
                .flat_map(|processor| processor["links"].as_array().into_iter().flatten())
                .any(|used| used.as_i64() == Some(link) || name.is_some_and(|name| used == name))
        })
        .or_else(|| {
            record["controllers"]
                .as_array()?
                .iter()
                .filter_map(|owner| usize::try_from(owner.as_u64()?).ok())
                .min()
        })
        .unwrap_or(0);
    Owners::from([home])
}

fn violation(
    events: &[InstructionEvent],
    selected: impl Fn(usize) -> bool,
    several: bool,
    runs_loops: bool,
    most: BigUint,
) -> Option<String> {
    let (total, held) = counts(events, 0..events.len(), true, &selected);
    if runs_loops {
        return (BigUint::from(held) > most).then(|| {
            format!(
                "{held} instructions, a rolled loop's body counted once; the controller holds at most {most}"
            )
        });
    }
    if total <= most {
        return None;
    }
    let mut message = format!("{total} instructions; the controller holds at most {most}");
    let mut loops = Vec::new();
    let mut index = 0;
    while index < events.len() {
        let InstructionKind::Loop { end, trips, .. } = events[index].kind else {
            index += 1;
            continue;
        };
        let body = index + 1..end;
        index = end;
        if trips <= 1 {
            continue;
        }
        let extra = counts(events, body.clone(), false, &selected).0 * (trips - 1);
        let start = if several {
            if extra == BigUint::ZERO {
                continue;
            }
            body.filter(|&event| selected(event))
                .find(|&event| !matches!(events[event].kind, InstructionKind::Loop { .. }))
                .and_then(|event| events[event].start)
                .map_or_else(|| "None".to_owned(), |start| start.to_string())
        } else {
            first_body_cycle(events, body).to_string()
        };
        loops.push(format!(
            "the loop of {trips} iterations from cycle {start} holds {extra} more"
        ));
    }
    if !loops.is_empty() {
        message.push_str(". It does not support 'loop', so rolled loops are unrolled for it: ");
        message.push_str(&loops.join("; "));
    }
    Some(message)
}

fn counts(
    events: &[InstructionEvent],
    range: Range<usize>,
    first: bool,
    selected: &impl Fn(usize) -> bool,
) -> (BigUint, usize) {
    let mut total = BigUint::ZERO;
    let mut held = 0;
    let mut index = range.start;
    while index < range.end {
        let event = &events[index];
        match event.kind {
            InstructionKind::Loop {
                trips,
                first: begins_at_zero,
                end,
            } => {
                let (body_total, body_held) = counts(
                    events,
                    index + 1..end,
                    first && begins_at_zero && event.first_iteration,
                    selected,
                );
                total += body_total * trips;
                held += body_held;
                index = end;
            }
            _ => {
                if selected(index) {
                    total += 1u8;
                    held += usize::from(first && event.first_iteration);
                }
                index += 1;
            }
        }
    }
    (total, held)
}

fn first_body_cycle(events: &[InstructionEvent], body: Range<usize>) -> i64 {
    let mut index = body.start;
    let mut first = None;
    while index < body.end {
        let event = &events[index];
        if let Some(start) = event.start {
            first = Some(first.map_or(start, |before: i64| before.min(start)));
        }
        index = match event.kind {
            InstructionKind::Loop { end, .. } => end,
            _ => index + 1,
        };
    }
    first.unwrap_or(0)
}
