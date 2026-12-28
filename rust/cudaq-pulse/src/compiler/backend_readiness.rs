// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, sync::Arc};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use serde_json::Value;

use crate::backends::{Backend, FORMAT, STRUCTURED_FORMAT};
use crate::export::ExportOptions;
use crate::formatting::PythonString;
use crate::{Error, ErrorCode, ErrorKind, Module, ReadoutResultWait, ResultWaitLine};

use super::{PreparedScheduleSource, Scheduled};

const MAX_ROUNDS: usize = 64;
type ReadoutKey = (i64, i64, Vec<i64>);

struct LateResult {
    event: i64,
    readout: ReadoutKey,
    line: ResultWaitLine,
    cycles: i64,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidBackendResultTiming(message.into())
}

fn exceeded(message: impl Into<String>) -> Error {
    Error::BackendResultTiming {
        message: message.into(),
        code: ErrorCode::LimitExceeded,
    }
}

fn unsupported_structured(error: &Error) -> bool {
    matches!(error, Error::InvalidExport(_)) || error.kind() == ErrorKind::Unsupported
}

fn export(
    scheduled: &Scheduled,
    controller: usize,
    backend: &impl Backend,
) -> Result<Option<Value>, Error> {
    let target = scheduled.target();
    let controller_count = target.export_control_system()["controllers"]
        .as_array()
        .map_or(1, |controllers| controllers.len().max(1));
    if controller >= controller_count {
        return Err(Error::IndexOutOfRange(format!(
            "controller {controller} is out of range for {controller_count} controllers"
        )));
    }
    let options = ExportOptions::new("", target);
    let formats = backend.formats();
    let structured = formats.contains(&STRUCTURED_FORMAT) && controller_count == 1;
    let flat = formats.contains(&FORMAT);
    let bytes = if structured {
        match scheduled.export_v2(&options) {
            Err(error) if unsupported_structured(&error) && flat => {
                scheduled.export_v1(&options, None)
            }
            Err(error) if unsupported_structured(&error) => return Ok(None),
            result => result,
        }
    } else if flat {
        let part = (controller_count > 1).then_some(controller);
        scheduled.export_v1(&options, part)
    } else {
        return Ok(None);
    };
    let bytes = match bytes {
        Err(error) if error.kind() == ErrorKind::Unsupported => return Ok(None),
        result => result?,
    };
    serde_json::from_slice(&bytes).map(Some).map_err(|error| {
        invalid(format!(
            "invalid controller document for result timing: {error}"
        ))
    })
}

fn items(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or_default()
}

fn carriers(line: &Value) -> Vec<i64> {
    if let Some(qudits) = line["qudits"].as_array() {
        qudits.iter().filter_map(Value::as_i64).collect()
    } else {
        line["qudit"].as_i64().into_iter().collect()
    }
}

fn flatten_events<'a>(value: &'a Value, rows: &mut Vec<&'a Value>) {
    for event in items(value) {
        rows.push(event);
        flatten_events(&event["body"], rows);
    }
}

fn late_results(
    document: &Value,
    program_clock: f64,
    backend: &impl Backend,
) -> Result<Vec<LateResult>, Error> {
    let mut flattened = Vec::new();
    flatten_events(&document["events"], &mut flattened);
    if flattened.iter().any(|row| row["kind"] == "probe") {
        return Ok(Vec::new());
    }
    let structured = document["format"] == STRUCTURED_FORMAT;
    let entries: BTreeMap<_, _> = flattened
        .into_iter()
        .enumerate()
        .filter_map(|(index, event)| {
            let index = if structured {
                i64::try_from(index).ok()?
            } else {
                event["index"].as_i64()?
            };
            Some((index, event))
        })
        .collect();
    let mut starts = BTreeMap::new();
    for event in entries.values() {
        let (Some(line), Some(start)) = (event["line"].as_i64(), event["start_cycles"].as_i64())
        else {
            continue;
        };
        for condition in items(&event["conditions"]) {
            for readout in items(&condition["readouts"])
                .iter()
                .filter_map(Value::as_i64)
            {
                let earliest = starts.entry((readout, line)).or_insert(start);
                *earliest = (*earliest).min(start);
            }
        }
    }
    if starts.is_empty() {
        return Ok(Vec::new());
    }
    let Some(ready) =
        backend
            .result_ready_cycles(document)
            .map_err(|error| Error::BackendResultTiming {
                message: format!(
                    "backend {}: result_ready_cycles() failed: {error}",
                    PythonString(backend.name())
                ),
                code: ErrorCode::Other,
            })?
    else {
        return Ok(Vec::new());
    };
    let lines: BTreeMap<_, _> = items(&document["lines"])
        .iter()
        .filter_map(|row| Some((row["line"].as_i64()?, row)))
        .collect();
    let controller_clock = document["clock_ghz"].as_f64().unwrap_or(program_clock);
    let ratio = (program_clock != controller_clock)
        .then(|| {
            let program = BigRational::from_float(program_clock)?;
            let local = BigRational::from_float(controller_clock)?;
            (controller_clock > 0.0).then(|| program / local)
        })
        .map(|ratio| ratio.ok_or_else(|| invalid("invalid controller clock for result timing")))
        .transpose()?;
    let mut late = Vec::new();
    for ((readout, line), ready_at) in ready {
        let Some(row) = entries
            .get(&readout)
            .filter(|event| event["kind"] == "readout")
        else {
            return Err(invalid(format!(
                "backend {}: result_ready_cycles() names event {readout}, which is not a readout of the program",
                PythonString(backend.name())
            )));
        };
        if starts
            .get(&(readout, line))
            .is_none_or(|&start| start >= ready_at)
        {
            continue;
        }
        let start = row["start_cycles"]
            .as_i64()
            .ok_or_else(|| invalid("readout has no start"))?;
        let after = row["duration_cycles"]
            .as_i64()
            .and_then(|duration| start.checked_add(duration))
            .and_then(|end| ready_at.checked_sub(end))
            .ok_or_else(|| invalid("readout result time overflows program cycles"))?;
        let cycles = match &ratio {
            Some(ratio) => (ratio * BigInt::from(after))
                .ceil()
                .to_integer()
                .to_i64()
                .ok_or_else(|| invalid("readout result wait overflows program cycles"))?,
            None => after,
        };
        let readout_qudit = carriers(row)
            .into_iter()
            .next()
            .or_else(|| {
                let line = lines.get(&row["line"].as_i64()?)?;
                carriers(line).into_iter().next()
            })
            .ok_or_else(|| invalid(format!("readout event {readout} has no carrier")))?;
        let branch = lines.get(&line).ok_or_else(|| {
            invalid(format!(
                "branch line {line} is not in the controller export"
            ))
        })?;
        let iteration: Vec<_> = items(&row["iteration"])
            .iter()
            .map(|coordinate| coordinate.as_i64().unwrap_or(-1))
            .collect();
        let qudits = carriers(branch);
        let lines = if qudits.is_empty() {
            vec![ResultWaitLine::Other(None)]
        } else {
            qudits
                .into_iter()
                .map(|qudit| match branch["role"].as_str() {
                    Some("drive") => ResultWaitLine::Drive(qudit),
                    Some("readout") => ResultWaitLine::Readout(qudit),
                    _ => ResultWaitLine::Other(Some(qudit)),
                })
                .collect()
        };
        late.extend(lines.into_iter().map(|line| LateResult {
            event: readout,
            readout: (readout_qudit, start, iteration.clone()),
            line,
            cycles,
        }));
    }
    Ok(late)
}

pub(super) fn settle(
    mut scheduled: Scheduled,
    controller: usize,
    backend: &impl Backend,
    prepare: impl FnOnce() -> Result<Arc<Module>, Error>,
) -> Result<Scheduled, Error> {
    let mut prepare = Some(prepare);
    let mut source = None;
    let mut waits = BTreeMap::new();
    for _ in 0..MAX_ROUNDS {
        let Some(document) = export(&scheduled, controller, backend)? else {
            return Ok(scheduled);
        };
        let late = late_results(&document, scheduled.clock_ghz, backend)?;
        if late.is_empty() {
            return Ok(scheduled);
        }
        let numbered;
        let reference = if let Some(prepare) = prepare.take() {
            let unscheduled = prepare()?;
            numbered = unscheduled.with_result_waits(&[])?;
            numbered.schedule(&scheduled.schedule)?;
            source = Some(unscheduled);
            &numbered
        } else {
            scheduled.module.as_ref()
        };
        let collected = reference.numbered_readouts(document["format"] == STRUCTURED_FORMAT)?;
        let mut ids = BTreeMap::new();
        for readout in collected {
            ids.entry((readout.qudit, readout.start, readout.iteration))
                .or_insert(readout.operation);
        }
        let mut grew = false;
        for late in late {
            let readout_operation = *ids.get(&late.readout).ok_or_else(|| {
                invalid(format!(
                    "result_ready_cycles(): readout event {} is not one the schedule places (its controller's own clock is not the program's?)",
                    late.event
                ))
            })?;
            let cycles = waits.entry((readout_operation, late.line)).or_insert(0);
            if late.cycles > *cycles {
                *cycles = late.cycles;
                grew = true;
            }
        }
        if !grew {
            return Err(exceeded(concat!(
                "a branch starts before its readout's result is ready, as the controller's ",
                "backend says, after the schedule held it to that wait"
            )));
        }
        let native: Vec<_> = waits
            .iter()
            .filter(|&(_, &cycles)| cycles > 0)
            .map(|(&(readout_operation, line), &cycles)| ReadoutResultWait {
                readout_operation,
                line,
                cycles,
            })
            .collect();
        let module = source
            .as_ref()
            .expect("retained source")
            .with_result_waits(&native)?;
        scheduled.prepared_source = if scheduled.callback_source().is_some() {
            Some(PreparedScheduleSource::for_callbacks(
                module.bind_values(&[])?,
            ))
        } else {
            None
        };
        module.schedule(&scheduled.schedule)?;
        scheduled.module = Arc::new(module);
    }
    Err(exceeded(format!(
        "placing branches after their readouts' results did not settle after {MAX_ROUNDS} schedules"
    )))
}
