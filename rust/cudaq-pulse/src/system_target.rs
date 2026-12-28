// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::dressing::Spectrum;
use super::{
    Frequency, PhysicalQudit, Problem, ProblemKind, QuantumSystem, SystemError, derive_spectrum,
};
use crate::units::gaussian_area_ns;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use serde_json::{Map, Number, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    f64::consts::PI,
    sync::LazyLock,
};

const PULSE_SHAPE_FIX: &str = "give finite pulse parameters or a published gate amplitude";

#[derive(serde::Deserialize)]
struct CarrierFrequencies {
    registered: BTreeMap<String, Vec<f64>>,
}

pub(super) struct RegisteredTarget {
    pub target: &'static str,
    pub carrier_frequencies: &'static [f64],
    pub description: &'static Value,
}

static REGISTERED_DESCRIPTIONS: LazyLock<BTreeMap<String, Value>> = LazyLock::new(|| {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/targets/registered_systems.json"
    )))
    .expect("the published preset physical descriptions are valid")
});

pub(super) fn registered_names() -> Vec<&'static str> {
    REGISTERED_DESCRIPTIONS
        .keys()
        .map(|spec| spec.split_once(':').map_or(spec.as_str(), |(name, _)| name))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

pub(super) fn registered(name: &str) -> Option<RegisteredTarget> {
    let target = match name {
        "atom_array:4:grid" => include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/parity/targets/atom_array.json"
        )),
        "cat_chain:2" => include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/parity/targets/cat_chain.json"
        )),
        "transmon_lattice:4" => include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/parity/targets/transmon_lattice.json"
        )),
        "transmon_surface17" => include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/parity/targets/transmon_surface17.json"
        )),
        _ => return None,
    };
    static FREQUENCIES: LazyLock<CarrierFrequencies> = LazyLock::new(|| {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/parity/systems/frame_frequencies.json"
        )))
        .expect("the published preset carrier-frequency data is valid")
    });
    Some(RegisteredTarget {
        target,
        carrier_frequencies: FREQUENCIES.registered.get(name)?.as_slice(),
        description: REGISTERED_DESCRIPTIONS.get(name)?,
    })
}

#[derive(serde::Deserialize)]
pub(super) struct RegisteredCalibration {
    pub default_run: String,
    pub runs: Vec<String>,
}

pub(super) fn registered_calibration(
    name: &str,
) -> Option<(&'static str, &'static RegisteredCalibration)> {
    static CALIBRATIONS: LazyLock<BTreeMap<String, RegisteredCalibration>> = LazyLock::new(|| {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/parity/targets/registered_calibrations.json"
        )))
        .expect("the published calibration references are valid")
    });
    CALIBRATIONS
        .get_key_value(name)
        .map(|(name, calibration)| (name.as_str(), calibration))
}

fn fail(path: &str, message: &str) -> SystemError {
    SystemError::Definition(vec![Problem {
        path: path.into(),
        kind: ProblemKind::Invalid,
        message: message.into(),
        value: None,
        fix: None,
    }])
}

fn ratio_json(value: &BigRational) -> Value {
    let numerator: Number = value
        .numer()
        .to_string()
        .parse()
        .expect("a decimal integer");
    let denominator: Number = value
        .denom()
        .to_string()
        .parse()
        .expect("a decimal integer");
    json!([numerator, denominator])
}

/// The continued-fraction denominator bound used for controller clocks.
pub(crate) fn controller_ratio(own: f64, program: f64) -> Option<[u64; 2]> {
    let value = BigRational::from_float(own / program)?;
    if !value.is_positive() {
        return None;
    }
    let chosen = crate::units::limit_denominator(value, 10_000);
    if (chosen.to_f64()? * program - own).abs() > 1e-9 * own {
        return None;
    }
    let numerator = chosen.numer().to_u64()?;
    (numerator != 0).then_some([numerator, chosen.denom().to_u64()?])
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn grid_of(ratio: [u64; 2], steps: u64, sample_step: u64) -> Option<u64> {
    let stride = ratio[1].checked_mul(steps)?;
    let grid = stride / gcd(ratio[0], stride);
    let common = (grid / gcd(grid, sample_step)).checked_mul(sample_step)?;
    (common <= 1 << 40).then_some(common)
}

fn links(control: &Value, order: &[String], controllers: &[Value]) -> Vec<Value> {
    let mut dispatch = BTreeMap::<u64, Map<String, Value>>::new();
    for controller in controllers {
        let Some(processors) = controller["limits"]["processors"].as_array() else {
            continue;
        };
        for (index, processor) in processors.iter().enumerate() {
            let keys = processor["dispatch_keys"]
                .as_object()
                .expect("validated processor keys");
            if keys.is_empty() {
                continue;
            }
            let label = controller["name"].as_str().expect("controller label");
            let source = format!("{label}.processors[{index}]");
            for link in processor["links"]
                .as_array()
                .expect("validated processor links")
            {
                let id = link.as_u64().unwrap_or_else(|| {
                    let name = link.as_str().expect("validated link name");
                    order
                        .iter()
                        .position(|known| known == name)
                        .expect("known link name") as u64
                });
                dispatch.entry(id).or_default().extend(
                    keys.iter()
                        .map(|(name, key)| (name.clone(), json!({"key": key, "source": source}))),
                );
            }
        }
    }
    let ids: BTreeSet<_> = (0..order.len() as u64)
        .chain(dispatch.keys().copied())
        .collect();
    ids.into_iter()
        .map(|id| {
            let name = usize::try_from(id).ok().and_then(|index| order.get(index));
            let link = name.map_or(&Value::Null, |name| &control["links"][name]);
            let mut row = json!({
                "id": id,
                "name": name,
                "controllers": link["controllers"],
                "fixed_ns": link["fixed_ns"].as_f64().unwrap_or(0.0),
                "bytes_per_ns": link["bytes_per_ns"].as_f64().unwrap_or(0.0),
                "feedback_ns": link["feedback_ns"].as_f64().unwrap_or(0.0),
                "slots": link["slots"].as_i64().unwrap_or(64),
                "slot_bytes": link["slot_bytes"].as_i64().unwrap_or(1024),
                "per_controller": link["per_controller"].as_bool().unwrap_or(false),
                "dispatch_keys": dispatch.remove(&id).unwrap_or_default(),
            });
            let integer_costs: Map<String, Value> = ["fixed_ns", "bytes_per_ns", "feedback_ns"]
                .into_iter()
                .filter_map(|key| {
                    let number = link.get(key)?.as_number()?;
                    (!number.is_f64()).then(|| (key.into(), Value::Number(number.clone())))
                })
                .collect();
            if !integer_costs.is_empty() {
                row["export_integer_costs"] = Value::Object(integer_costs);
            }
            row
        })
        .collect()
}

fn line_ids(lines: &Value) -> BTreeSet<i64> {
    lines
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(crate::target::line_carriers)
        .collect()
}

fn target_limits(controller: &Value) -> Value {
    let mut limits = controller_limits(controller);
    if let Some(lines) = limits["readout_lines"].as_array_mut() {
        for item in lines {
            if let Some(line) = item.as_object_mut()
                && line.remove("return_delay_ns").is_some()
                && line.len() == 1
                && let Some(qudit) = line.get("qudit").and_then(Value::as_i64)
            {
                *item = json!(qudit);
            }
        }
    }
    limits
}

fn line_delay_parts(
    ns: f64,
    timestep_ns: f64,
    own_ghz: f64,
    fine_max: f64,
    fine_step: f64,
    tolerance: f64,
) -> Result<(f64, f64), &'static str> {
    const EPSILON: f64 = 1e-9;
    let steps = ns / timestep_ns;
    if fine_max == 0.0 {
        let whole = steps.round_ties_even();
        let rest = ns - whole * timestep_ns;
        if rest.abs() < EPSILON || rest.abs() * own_ghz <= tolerance + EPSILON {
            return Ok((whole, 0.0));
        }
        return Err("delay_ns is not on the controller's timestep and no fine delay is available");
    }
    let whole = (steps + EPSILON).floor();
    let rest = ns - whole * timestep_ns;
    if rest.abs() < EPSILON {
        return Ok((whole, 0.0));
    }
    if fine_step > 0.0 {
        let top = (fine_max / fine_step + EPSILON).floor() * fine_step;
        let added = ((rest / fine_step + 0.5 + EPSILON).floor() * fine_step).min(top);
        if (rest - added).abs() <= fine_step / 2.0 + EPSILON * rest.abs().max(fine_max).max(1.0) {
            return Ok((whole, added));
        }
        return Err("delay_ns is more than half a step beyond the controller's fine delay range");
    }
    if rest > fine_max + EPSILON {
        return Err("delay_ns exceeds the controller's max_fine_delay_ns");
    }
    Ok((whole, rest))
}

fn native_line_delays(
    controller: &Value,
    controller_index: usize,
    include_ownership: bool,
    grid: u64,
    program_ghz: f64,
    own_ghz: f64,
) -> Result<Vec<Value>, SystemError> {
    let step_ns = grid as f64 / program_ghz;
    let fine_max = controller["max_fine_delay_ns"].as_f64().unwrap_or_default();
    let fine_step = controller["fine_delay_step_ns"]
        .as_f64()
        .unwrap_or_default();
    let tolerance = controller["alignment_tolerance_cycles"]
        .as_f64()
        .unwrap_or_default();
    let mut rows = BTreeMap::new();
    for (readout, field) in [(false, "drive_lines"), (true, "readout_lines")] {
        for (index, line) in controller[field]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let ns = line["delay_ns"].as_f64().unwrap_or_default();
            if !include_ownership && ns == 0.0 {
                continue;
            }
            let path = || {
                format!("control_system.controllers[{controller_index}].{field}[{index}].delay_ns")
            };
            let (whole, fine) =
                line_delay_parts(ns, step_ns, own_ghz, fine_max, fine_step, tolerance)
                    .map_err(|message| fail(&path(), message))?;
            let cycles = whole * grid as f64;
            if !cycles.is_finite() || cycles > (1_u64 << 60) as f64 {
                return Err(fail(&path(), "delay_ns is more than 2**60 program cycles"));
            }
            if include_ownership || cycles > 0.0 || fine > 0.0 {
                for carrier in crate::target::line_carriers(line) {
                    rows.insert(
                        (readout, carrier),
                        json!([readout, carrier, controller_index, cycles as i64, fine]),
                    );
                }
            }
        }
    }
    Ok(rows.into_values().collect())
}

pub(super) fn system_controller(controller: &Value) -> Value {
    let mut row = controller_limits(controller);
    let fields = row
        .as_object_mut()
        .expect("controller limits are a mapping");
    for key in [
        "max_condition_readouts",
        "max_slew_per_ns",
        "max_frequency_offset_hz",
    ] {
        if fields.get(key).is_some_and(Value::is_null) {
            fields.remove(key);
        }
    }
    if fields
        .get("max_line_instructions")
        .and_then(Value::as_object)
        .is_some_and(|v| v.is_empty())
    {
        fields.remove("max_line_instructions");
    }
    if fields["waveform_memory"].as_str() == Some("per_line") {
        fields.remove("waveform_memory");
    }
    if controller["peer_latency_cycles"].is_null() {
        fields.remove("peer_latency_cycles");
    }
    row["backend"] = controller["backend"].clone();
    if controller["persistent_frames"].as_bool() == Some(true) {
        row["persistent_frames"] = json!(true);
    }
    if controller["fine_delay_step_ns"]
        .as_f64()
        .is_some_and(|v| v != 0.0)
    {
        row["fine_delay_step_ns"] = controller["fine_delay_step_ns"].clone();
    }
    if let Ok(shot) = crate::controller::Shot::from_dict(&controller["shot"])
        && shot != crate::controller::Shot::default()
    {
        row["shot"] = shot.as_dict();
    }
    row
}

pub(super) fn system_control(control: &Value) -> Value {
    let controllers = control["controllers"]
        .as_array()
        .into_iter()
        .flatten()
        .map(system_controller)
        .collect::<Vec<_>>();
    let mut links = serde_json::Map::new();
    if let Some(input) = control["links"].as_object() {
        for (name, link) in input {
            let mut row = json!({
                "fixed_ns": link.get("fixed_ns").cloned().unwrap_or(json!(0.0)),
                "bytes_per_ns": link.get("bytes_per_ns").cloned().unwrap_or(json!(0.0)),
                "feedback_ns": link.get("feedback_ns").cloned().unwrap_or(json!(0.0)),
                "slots": link.get("slots").cloned().unwrap_or(json!(64)),
                "slot_bytes": link.get("slot_bytes").cloned().unwrap_or(json!(1024)),
            });
            if link["controllers"].is_array() {
                row["controllers"] = link["controllers"].clone();
            }
            if link["per_controller"].as_bool() == Some(true) {
                row["per_controller"] = json!(true);
            }
            links.insert(name.clone(), row);
        }
    }
    let mut result = json!({
        "controllers": controllers,
        "links": links,
        "max_concurrent_drives": control["max_concurrent_drives"],
        "max_concurrent_readouts": control["max_concurrent_readouts"],
        "line_switch_penalty_cycles": control["line_switch_penalty_cycles"].as_u64().unwrap_or(0),
    });
    if !control["reference_clock_ghz"].is_null() {
        result["reference_clock_ghz"] = control["reference_clock_ghz"].clone();
    }
    result
}

fn controller_limits(controller: &Value) -> Value {
    let mut limits = json!({
        "clock_ghz": null, "clock_skew_cycles": 0, "cycles_per_timestep": 1,
        "instruction_cycles": 1, "min_idle_cycles": 0, "sample_rate_ghz": null,
        "waveform_memory_samples": null, "max_frequencies_per_line": null,
        "detectors": {}, "detector_recovery_cycles": 0, "feedback_latency_cycles": 0,
        "max_pulses": null, "max_fine_delay_ns": 0.0, "alignment_tolerance_cycles": 0,
        "supports_timeouts": true, "drive_lines": [], "readout_lines": [],
        "supports": null, "model": null, "version": null, "peer_latency_cycles": 0,
        "waveform_memory": "per_line", "max_line_instructions": {},
        "max_condition_readouts": null, "max_slew_per_ns": null, "max_frequency_offset_hz": null,
    });
    if let Some(fields) = controller.as_object() {
        for (key, value) in fields {
            if matches!(
                key.as_str(),
                "backend"
                    | "persistent_frames"
                    | "fine_delay_step_ns"
                    | "shot"
                    | "move_lines"
                    | "acquisition_stop_dead_cycles"
            ) {
                continue;
            }
            if value.is_null() && (limits.get(key).is_none() || key == "peer_latency_cycles") {
                continue;
            }
            if value.as_array().is_some_and(Vec::is_empty)
                && matches!(key.as_str(), "update_buses" | "processors")
            {
                continue;
            }
            if (value.as_bool() == Some(false)
                && matches!(key.as_str(), "blocks_on_calls" | "space_updates"))
                || (key == "min_pulse_cycles" && value.as_u64() == Some(0))
            {
                continue;
            }
            limits[key] = value.clone();
        }
    }
    limits
}

fn control(system: &QuantumSystem) -> Result<(Value, u64, [u64; 2]), SystemError> {
    let input = system.control_system.as_ref().unwrap_or(&Value::Null);
    let controllers = input["controllers"]
        .as_array()
        .map_or(&[][..], Vec::as_slice);
    let multiple = controllers.len() > 1;
    let extra_skew = u64::from(input["reference_clock_ghz"].is_null());
    let mut rows = Vec::new();
    let mut owners = Vec::new();
    let mut native_controllers = Vec::new();
    let mut native_lines = Vec::new();
    let mut program_limits = Vec::new();
    let mut latency = 0u64;
    let mut default_grid = 1;
    let mut default_sample_rate = [1, 1];
    let mut common_grid = 1;
    for (index, controller) in controllers.iter().enumerate() {
        let path = format!("control_system.controllers[{index}]");
        let own = controller["clock_ghz"].as_f64().unwrap_or(system.clock_ghz);
        let ratio = controller_ratio(own, system.clock_ghz).ok_or_else(|| {
            fail(
                "clock_ghz",
                "controller and program clocks have no integral ratio",
            )
        })?;
        let sampling = controller["sample_rate_ghz"].as_f64();
        let sample_rate = if let Some(frequency) = sampling {
            controller_ratio(frequency, system.clock_ghz).ok_or_else(|| {
                fail(
                    &format!("{path}.sample_rate_ghz"),
                    "sample rate has no integral ratio",
                )
            })?
        } else {
            ratio
        };
        let samples_per_own_cycle = match sampling {
            Some(frequency) => controller_ratio(frequency, own).ok_or_else(|| {
                fail(
                    &format!("{path}.sample_rate_ghz"),
                    "sample rate has no controller-cycle ratio",
                )
            })?,
            None => [1, 1],
        };
        let steps = controller["cycles_per_timestep"].as_u64().unwrap_or(1);
        let grid = grid_of(
            ratio,
            steps,
            if sampling.is_some() {
                sample_rate[1]
            } else {
                1
            },
        )
        .ok_or_else(|| {
            fail(
                &format!("{path}.cycles_per_timestep"),
                "invalid common timestep",
            )
        })?;
        common_grid = grid_of([1, common_grid], 1, grid).ok_or_else(|| {
            fail(
                "control_system.controllers",
                "the common timestep exceeds 2**40 program cycles",
            )
        })?;
        if index == 0 {
            default_grid = grid;
            default_sample_rate = sample_rate;
        }
        native_lines.extend(native_line_delays(
            controller,
            index,
            multiple,
            grid,
            system.clock_ghz,
            own,
        )?);
        let feedback = controller["feedback_latency_cycles"].as_u64().unwrap_or(0);
        let ready = (u128::from(feedback) * u128::from(ratio[1])).div_ceil(u128::from(ratio[0]));
        let ready = u64::try_from(ready).map_err(|_| {
            fail(
                &format!("{path}.feedback_latency_cycles"),
                "feedback latency is too large",
            )
        })?;
        latency = latency.max(ready);

        let duration_ns = controller["max_program_duration"].as_f64();
        let duration_cycles =
            duration_ns.map(|ns| ((ns * system.clock_ghz + 1e-9).floor() as u64).max(1));
        let label = match controller["model"].as_str().filter(|v| !v.is_empty()) {
            Some(model) => format!("controllers[{index}] ({model})"),
            None => format!("controllers[{index}]"),
        };
        let persistent = controller["persistent_frames"].as_bool().unwrap_or(false);
        let blocks = controller["blocks_on_calls"].as_bool().unwrap_or(false);
        // Python's one-controller compile path records its grid and state flags.
        // Peer latency, clock skew, and placement apply to multiple controllers.
        if multiple {
            let peers = &controller["peer_latency_cycles"];
            let mut by_index = BTreeMap::new();
            for (peer, value) in peers.as_object().into_iter().flat_map(Map::iter) {
                by_index.insert(peer.parse::<usize>().expect("validated peer index"), value);
            }
            let scalar = if peers.is_object() {
                None
            } else {
                Some(peers.as_u64().unwrap_or(0))
            };
            let skew = controller["clock_skew_cycles"].as_u64().unwrap_or_default();
            let skew = skew
                .checked_add(extra_skew)
                .ok_or_else(|| fail(&path, "clock skew is too large"))?;
            native_controllers.push(json!([
                grid,
                ratio[0],
                ratio[1],
                feedback,
                scalar,
                by_index.into_iter().collect::<Vec<_>>(),
                skew,
                false,
                blocks
            ]));
        } else if grid > 1 || persistent || blocks {
            native_controllers.push(json!([grid, 1, 1, 0, null, [], 0, persistent, blocks]));
        }
        if let Some(duration) = duration_ns {
            program_limits.push(json!([index, duration, label]));
        }
        rows.push(json!({
            "index": index,
            "name": label,
            "grid_cycles": grid,
            "clock_ratio": ratio,
            "sample_rate": sample_rate,
            "samples_per_controller_cycle": samples_per_own_cycle,
            "min_spacing_cycles": controller["instruction_cycles"].as_u64().unwrap_or(1)
                + controller["min_idle_cycles"].as_u64().unwrap_or(0),
            "max_program_duration_cycles": duration_cycles,
            "persistent_tone_state": persistent,
            "limits": target_limits(controller),
        }));
        for (role, field) in [("drive", "drive_lines"), ("readout", "readout_lines")] {
            for carrier in line_ids(&controller[field]) {
                owners.push(json!({"role": role, "qudit": carrier, "controller": index}));
            }
        }
    }
    if multiple {
        latency = longest_readout_latency(controllers, &native_controllers)?;
        native_lines.sort_by_key(|row| (row[0].as_bool(), row[1].as_i64()));
        owners.sort_by(|left, right| {
            left["role"]
                .as_str()
                .cmp(&right["role"].as_str())
                .then_with(|| left["qudit"].as_i64().cmp(&right["qudit"].as_i64()))
        });
    }
    let links = links(input, &system.link_order, &rows);
    let clock_uncertainty = if multiple {
        controller_uncertainty(&native_controllers)
    } else {
        Vec::new()
    };
    let native_links: Vec<_> = links
        .iter()
        .map(|link| {
            let per_controller = link["per_controller"].as_bool().unwrap_or(false);
            let uncertainty = if multiple && !per_controller {
                link_uncertainty_ns(&clock_uncertainty, &link["controllers"], system.clock_ghz)
            } else {
                0.0
            };
            let name = if multiple && per_controller {
                link["name"].as_str().unwrap_or("")
            } else {
                ""
            };
            json!([
                link["id"],
                link["fixed_ns"],
                link["bytes_per_ns"],
                link["feedback_ns"],
                uncertainty,
                link["slots"],
                link["slot_bytes"],
                link["per_controller"],
                name
            ])
        })
        .collect();
    let mut value = json!({
        "drive_lanes": input["max_concurrent_drives"].as_u64().unwrap_or(4),
        "readout_lanes": input["max_concurrent_readouts"].as_u64().unwrap_or(2),
        "max_concurrent_drives": input["max_concurrent_drives"],
        "max_concurrent_readouts": input["max_concurrent_readouts"],
        "readout_latency_cycles": latency,
        "line_switch_penalty_cycles": input["line_switch_penalty_cycles"].as_u64().unwrap_or(0),
        "reference_clock_ghz": input["reference_clock_ghz"],
        "controllers": rows,
        "line_owners": owners,
        "links": links,
    });
    if !(native_lines.is_empty()
        && native_controllers.is_empty()
        && program_limits.is_empty()
        && native_links.is_empty())
    {
        value["native"] = json!({
            "lines": native_lines,
            "controllers": native_controllers,
            "program_limits": program_limits,
            "links": native_links,
        });
    }
    Ok((value, default_grid, default_sample_rate))
}

fn controller_cycles_to_program(native: &Value, cycles: u64) -> BigRational {
    let num = native[1].as_u64().expect("controller clock numerator");
    let den = native[2].as_u64().expect("controller clock denominator");
    BigRational::from_integer(cycles.into()) * BigRational::new(den.into(), num.into())
}

fn controller_uncertainty(native: &[Value]) -> Vec<BigRational> {
    native
        .iter()
        .map(|controller| {
            controller_cycles_to_program(controller, controller[6].as_u64().expect("clock skew"))
        })
        .collect()
}

fn link_uncertainty_ns(uncertainty: &[BigRational], scope: &Value, clock_ghz: f64) -> f64 {
    let mut reached = if let Some(indices) = scope.as_array() {
        indices
            .iter()
            .filter_map(|value| uncertainty.get(value.as_u64()? as usize))
            .collect::<Vec<_>>()
    } else {
        uncertainty.iter().collect()
    };
    reached.sort_unstable_by(|left, right| right.cmp(left));
    if let [first, second, ..] = reached.as_slice() {
        let clock = BigRational::from_float(clock_ghz).expect("validated program clock");
        ((*first + *second) / clock)
            .to_f64()
            .expect("representable link uncertainty")
    } else {
        0.0
    }
}

fn longest_readout_latency(controllers: &[Value], native: &[Value]) -> Result<u64, SystemError> {
    let scale = |index: usize, cycles: u64| controller_cycles_to_program(&native[index], cycles);
    let feedback: Vec<_> = native
        .iter()
        .map(|controller| controller[3].as_u64().unwrap())
        .collect();
    let uncertainty = controller_uncertainty(native);
    let mut readers: Vec<_> = controllers
        .iter()
        .enumerate()
        .filter(|(_, controller)| !line_ids(&controller["readout_lines"]).is_empty())
        .map(|(i, _)| i)
        .collect();
    let mut users: Vec<_> = controllers
        .iter()
        .enumerate()
        .filter(|(_, controller)| {
            ["readout_lines", "drive_lines"]
                .iter()
                .any(|role| !line_ids(&controller[*role]).is_empty())
        })
        .map(|(i, _)| i)
        .collect();
    if readers.is_empty() {
        readers.extend(0..controllers.len());
    }
    if users.is_empty() {
        users.extend(0..controllers.len());
    }
    let mut upper = BigRational::from_integer(0.into());
    for reader in readers {
        upper = upper.max(scale(reader, feedback[reader]));
        for &user in &users {
            if reader == user {
                continue;
            }
            let peer = &controllers[reader]["peer_latency_cycles"];
            let cycles = peer
                .as_u64()
                .or_else(|| peer[user.to_string()].as_u64())
                .unwrap_or_default();
            let own = feedback[reader].checked_add(cycles).ok_or_else(|| {
                fail(
                    "control_system.controllers",
                    "feedback latency is too large",
                )
            })?;
            upper = upper.max(scale(reader, own) + &uncertainty[reader] + &uncertainty[user]);
        }
    }
    upper
        .ceil()
        .to_integer()
        .to_u64()
        .filter(|cycles| *cycles <= i64::MAX as u64)
        .ok_or_else(|| {
            fail(
                "control_system.controllers",
                "feedback latency is too large",
            )
        })
}

pub(super) fn linear_drive_scale(qudit: &PhysicalQudit) -> Result<Option<f64>, SystemError> {
    qudit
        .drive
        .as_ref()
        .map(|drive| scale_for_drive(qudit, drive))
        .transpose()
}

pub(super) fn scale_for_drive(
    qudit: &PhysicalQudit,
    drive: &super::Drive,
) -> Result<f64, SystemError> {
    if let Some(rate) = drive.amplitude_scale_rad_per_ns {
        return Ok(rate);
    }
    if let Some(x) = qudit.gate("x", [0, 1]) {
        let amplitude = x
            .fields
            .get("amplitude")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if amplitude != 0.0 {
            let path = format!("qudits[{}].calibrations", qudit.index);
            let duration = x
                .fields
                .get("duration_ns")
                .and_then(Value::as_f64)
                .ok_or_else(|| fail(&path, PULSE_SHAPE_FIX))?;
            let sigma = x
                .fields
                .get("sigma_ns")
                .and_then(Value::as_f64)
                .ok_or_else(|| fail(&path, PULSE_SHAPE_FIX))?;
            return Ok(PI / (amplitude * gaussian_area_ns(duration, sigma)));
        }
    }
    Ok(1.0)
}

pub(super) fn scale_for_transition(
    qudit: &PhysicalQudit,
    [lower, upper]: [usize; 2],
    scale: f64,
) -> f64 {
    if lower.checked_add(1) == Some(upper)
        && (qudit.frequency != Frequency::OwnCarrier || qudit.anharmonicity_hz.is_some())
    {
        scale * (upper as f64).sqrt()
    } else {
        scale
    }
}

#[derive(Clone, Copy)]
struct Drag {
    length: f64,
    width: f64,
    amplitude: f64,
    beta: f64,
    phase: f64,
}

fn drag(q: &PhysicalQudit, name: &str, at: [usize; 2]) -> Result<Option<Drag>, SystemError> {
    if let Some(calibration) = q.gate(name, at) {
        let fields = &calibration.fields;
        let path = format!("qudits[{}].calibrations", q.index);
        let length = fields
            .get("duration_ns")
            .and_then(Value::as_f64)
            .ok_or_else(|| fail(&path, PULSE_SHAPE_FIX))?;
        let width = fields
            .get("sigma_ns")
            .and_then(Value::as_f64)
            .ok_or_else(|| fail(&path, PULSE_SHAPE_FIX))?;
        if length <= 0.0 || width <= 0.0 {
            return Err(fail(&path, PULSE_SHAPE_FIX));
        }
        let beta = fields.get("beta_ns").and_then(Value::as_f64).unwrap_or(0.0);
        let phase = fields
            .get("phase_rad")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let amplitude = if let Some(amplitude) = fields.get("amplitude").and_then(Value::as_f64) {
            amplitude
        } else {
            let scale = scale_for_transition(q, at, linear_drive_scale(q)?.unwrap_or(1.0));
            let divisor = if matches!(name, "x90" | "y90") {
                2.0
            } else {
                1.0
            };
            let area = fields
                .get("area_rad")
                .and_then(Value::as_f64)
                .unwrap_or(PI / divisor);
            area / (scale * gaussian_area_ns(length, width))
        };
        if !amplitude.is_finite() {
            return Err(fail(&path, PULSE_SHAPE_FIX));
        }
        return Ok(Some(Drag {
            length,
            width,
            amplitude,
            beta,
            phase,
        }));
    }
    match name {
        "x90" => Ok(drag(q, "x", at)?.map(|mut result| {
            result.amplitude /= 2.0;
            result
        })),
        "y" | "y90" => Ok(
            drag(q, if name == "y" { "x" } else { "x90" }, at)?.map(|mut result| {
                result.phase += PI / 2.0;
                result
            }),
        ),
        _ => Ok(None),
    }
}

fn gate_rows(system: &QuantumSystem) -> Result<Vec<Value>, SystemError> {
    let mut rows = Vec::new();
    for (id, qudit) in system.qudits() {
        let mut transitions = BTreeSet::from([[0, 1]]);
        transitions.extend(qudit.calibrations.iter().filter_map(|c| c.transition));
        for gate in ["readout", "s", "t", "x", "x90", "y", "y90", "z"] {
            for &at in &transitions {
                let pulse = match gate {
                    "s" | "t" | "z" => {
                        let default = match gate {
                            "s" => PI / 2.0,
                            "t" => PI / 4.0,
                            _ => PI,
                        };
                        let phase = qudit
                            .gate(gate, at)
                            .and_then(|c| c.fields.get("phase_rad"))
                            .and_then(Value::as_f64)
                            .unwrap_or(default);
                        json!({"shape": "virtual_z", "phase_rad": phase})
                    }
                    "readout" => {
                        let Some(calibration) = qudit.gate(gate, at) else {
                            continue;
                        };
                        json!({
                            "shape": "readout",
                            "duration_ns": calibration.fields.get("duration_ns").and_then(Value::as_f64),
                            "amplitude": calibration.fields.get("amplitude").and_then(Value::as_f64),
                            "sigma_ns": calibration.fields.get("sigma_ns").and_then(Value::as_f64),
                            "integration_ns": calibration.fields.get("integration_ns").and_then(Value::as_f64),
                        })
                    }
                    _ => {
                        let Some(result) = drag(qudit, gate, at)? else {
                            continue;
                        };
                        let phase = result.phase;
                        json!({
                            "shape": "drag",
                            "duration_ns": result.length,
                            "sigma_ns": result.width,
                            "amplitude": result.amplitude,
                            "beta_ns": result.beta,
                            "phase_rad": phase,
                            "phase_rotation": (phase != 0.0).then(|| [phase.cos(), phase.sin()]),
                        })
                    }
                };
                rows.push(json!({"qudit": id, "gate": gate, "transition": at, "pulse": pulse}));
            }
        }
    }
    Ok(rows)
}

/// Apply the measured parts of a registered system while reusing its wiring.
pub(super) fn registered_measurements(
    system: &QuantumSystem,
    previous: &crate::Target,
) -> Result<Option<crate::Target>, SystemError> {
    let Some(source) = &system.source_calibration else {
        return Ok(None);
    };
    let mut target: Value =
        serde_json::from_str(&previous.canonical_json()).map_err(SystemError::Json)?;
    if source.couplings != system.couplings {
        let spectrum = derive_spectrum(
            &system.model,
            &system.qudits,
            &system.couplings,
            system.dress,
        )?;
        let measured = document(system, &spectrum)?;
        for field in [
            "qudit_frequencies_hz",
            "readout_frequencies_hz",
            "line_tones",
            "derived_numeric",
        ] {
            target[field] = measured[field].clone();
        }
    }

    let changed: BTreeSet<_> = system
        .qudits
        .iter()
        .filter(|(id, qudit)| qudit.calibrations != source.qudits[id].calibrations)
        .map(|(&id, _)| id)
        .collect();
    if !changed.is_empty() {
        let current = gate_rows(system)?;
        let saved = target["gate_calibrations"]
            .as_array()
            .expect("validated target gate rows");
        let mut by_carrier = BTreeMap::<i64, Vec<Value>>::new();
        for (rows, take_changed) in [(saved.as_slice(), false), (current.as_slice(), true)] {
            for row in rows {
                let Some(qudit) = row["qudit"].as_i64() else {
                    continue;
                };
                if changed.contains(&qudit) == take_changed {
                    by_carrier.entry(qudit).or_default().push(row.clone());
                }
            }
        }
        target["gate_calibrations"] = json!(by_carrier.into_values().flatten().collect::<Vec<_>>());
    }

    if system.control_system().is_none() {
        let lines = target["coupling_lines"]
            .as_array_mut()
            .expect("validated coupling lines");
        lines.retain(|line| {
            let Some([qudit]) = line["qudits"].as_array().map(Vec::as_slice) else {
                return true;
            };
            qudit
                .as_i64()
                .is_none_or(|id| !source.tunings.contains_key(&id))
        });
        for line in measured_couplings(system) {
            if !lines
                .iter()
                .any(|existing| existing["qudits"] == line["qudits"])
            {
                lines.push(line);
            }
        }
        lines.sort_by(|left, right| {
            let ids = |line: &Value| {
                line["qudits"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_i64)
                    .collect::<Vec<_>>()
            };
            ids(left).cmp(&ids(right))
        });
    }

    let bytes = serde_json::to_vec(&target).map_err(SystemError::Json)?;
    let mut calibrated = crate::Target::from_json(bytes).map_err(SystemError::Target)?;
    calibrated.set_unit_warning_carriers(
        system
            .qudits
            .values()
            .map(|qudit| qudit.frequency.compiler_hz()),
    );
    Ok(Some(calibrated))
}

fn measured_couplings(system: &QuantumSystem) -> Vec<Value> {
    let mut reached = BTreeSet::new();
    for &qudit in system.qudits().keys() {
        if system.has_qudit_tuning(qudit) {
            reached.insert(vec![qudit]);
        }
    }
    for pair in system
        .tuning_curves
        .controls
        .keys()
        .chain(system.coupling_control_callbacks.keys())
    {
        reached.insert(pair.to_vec());
    }
    reached
        .into_iter()
        .map(|qudits| {
            json!({
                "controller": null,
                "qudits": qudits,
                "grid_cycles": 0,
                "sample_rate": [1, 1],
                "limits": {},
            })
        })
        .collect()
}

fn coupling_lines(system: &QuantumSystem, controls: &Value) -> Result<Vec<Value>, SystemError> {
    let Some(control) = system.control_configuration() else {
        return Ok(measured_couplings(system));
    };
    let mut rows = Vec::new();
    for (controller_index, controller) in control.controllers().enumerate() {
        let settings = controller.settings()?;
        let clock = settings.clock_ghz.unwrap_or(system.clock_ghz);
        let ratio = controller_ratio(clock, system.clock_ghz).ok_or_else(|| {
            fail(
                "clock_ghz",
                "controller and program clocks have no integral ratio",
            )
        })?;
        let rate = &controls["controllers"][controller_index]["sample_rate"];
        let sample_rate = [rate[0].as_u64().unwrap(), rate[1].as_u64().unwrap()];
        for (index, line) in controller.coupling_lines().enumerate() {
            let path =
                format!("control_system.controllers[{controller_index}].coupling_lines[{index}]");
            let line = line.map_err(|error| fail(&path, &error.to_string()))?;
            let options = line.options();
            let reached = match line.qudits() {
                [qudit] => system.has_qudit_tuning(*qudit),
                [a, b] => system.has_pair_control(*a, *b),
                _ => false,
            };
            if !reached {
                return Err(fail(
                    &path,
                    "no tuning or coupling control is defined for this output",
                ));
            }
            if options.delay_ns != 0.0 {
                return Err(fail(
                    &path,
                    "cudaq-pulse.target/1 cannot describe coupling line delays",
                ));
            }
            let explicit_rate = options.sample_rate_ghz.or(settings.sample_rate_ghz);
            let rate = match options.sample_rate_ghz {
                Some(ghz) => controller_ratio(ghz, system.clock_ghz)
                    .ok_or_else(|| fail(&path, "sample rate has no integral ratio"))?,
                None => sample_rate,
            };
            let grid = if options.cycles_per_timestep.is_some() || options.sample_rate_ghz.is_some()
            {
                grid_of(
                    ratio,
                    options
                        .cycles_per_timestep
                        .unwrap_or(settings.cycles_per_timestep),
                    explicit_rate.map_or(1, |_| rate[1]),
                )
                .ok_or_else(|| fail(&path, "invalid coupling-line timestep"))?
            } else {
                0
            };
            rows.push(json!({
                "controller": controller_index,
                "qudits": line.qudits(),
                "grid_cycles": grid,
                "sample_rate": rate,
                "limits": options,
            }));
        }
    }
    Ok(rows)
}

pub(super) fn document(system: &QuantumSystem, spectrum: &Spectrum) -> Result<Value, SystemError> {
    let ids: Vec<_> = system.qudits.keys().copied().collect();
    let carrier_count = ids.iter().zip(0..).take_while(|(id, n)| **id == *n).count();
    let size = ids.last().map_or(Ok(0), |&id| {
        usize::try_from(id)
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| fail("qudits", "carrier table is too large"))
    })?;
    let mut frequencies = Vec::new();
    let mut readouts = Vec::new();
    for table in [&mut frequencies, &mut readouts] {
        table
            .try_reserve_exact(size)
            .map_err(|_| fail("qudits", "carrier table is too large"))?;
        table.resize(size, json!(0.0));
    }
    let mut derived_frequencies = Vec::new();
    let mut derived_readouts = Vec::new();
    let mut tones = Vec::new();
    let mut derived_tones = Vec::new();
    let mut depletion = Vec::new();

    for &id in &ids {
        let index = usize::try_from(id).expect("validated carrier index");
        let qudit = &system.qudits[&id];
        let delay = qudit.depletion_ns();
        if delay > 0.0 {
            depletion.resize(size, 0.0);
            depletion[index] = delay;
        }
        let frequency = spectrum.frequency(id).expect("validated spectrum");
        let readout = qudit.readout.as_ref().and_then(|r| r.frequency);
        let readout_hz = readout.map_or(frequency, Frequency::compiler_hz);
        let derived = spectrum.is_derived_frequency(id);
        let readout_derived = derived && readout.is_none();
        if derived {
            derived_frequencies.push(json!({"qudit": id, "frequency_hz": frequency}));
            frequencies[index] = Value::Null;
        } else {
            frequencies[index] = json!(frequency);
        }
        if readout_derived {
            derived_readouts.push(json!({"qudit": id, "frequency_hz": readout_hz}));
            readouts[index] = Value::Null;
        } else {
            readouts[index] = json!(readout_hz);
        }

        let mut drive_tones = Vec::new();
        for (transition, tone) in system.line_tones(id)? {
            let derived = spectrum.is_derived_tone(id, transition);
            if derived {
                derived_tones.push(json!({
                    "qudit": id, "is_readout": false, "transition": transition, "frequency_hz": tone,
                }));
            }
            drive_tones.push(
                json!({"transition": transition, "frequency_hz": (!derived).then_some(tone)}),
            );
        }
        tones.push(json!({"qudit": id, "is_readout": false, "default_transition": [0, 1], "tones": drive_tones}));
        if readout_derived {
            derived_tones.push(json!({
                "qudit": id, "is_readout": true, "transition": [0, 1], "frequency_hz": readout_hz,
            }));
        }
        tones.push(json!({
            "qudit": id, "is_readout": true, "default_transition": [0, 1],
            "tones": [{"transition": [0, 1], "frequency_hz": (!readout_derived).then_some(readout_hz)}],
        }));
    }
    let (control, grid, sample_rate) = control(system)?;
    let mut grids = Vec::new();
    let owners: BTreeMap<_, _> = control["line_owners"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|row| {
            Some((
                (row["role"].as_str()?, row["qudit"].as_i64()?),
                row["controller"].as_u64()? as usize,
            ))
        })
        .collect();
    for role in ["drive", "readout"] {
        for &id in &ids {
            let owner = owners.get(&(role, id)).copied().unwrap_or_default();
            let controller = &control["controllers"][owner];
            let grid_cycles = controller["grid_cycles"].as_u64().unwrap_or(grid);
            let rate = controller["sample_rate"]
                .as_array()
                .map_or(sample_rate, |rate| {
                    [rate[0].as_u64().unwrap(), rate[1].as_u64().unwrap()]
                });
            grids.push(json!({
                "role": role, "qudit": id, "grid_cycles": grid_cycles, "sample_rate": rate,
            }));
        }
    }
    let coupling = coupling_lines(system, &control)?;
    let move_lines: Vec<_> = system
        .authored_move_lines()
        .enumerate()
        .map(|(index, (controller, line))| {
            // The target/1 flag marks rules that must be attached after reading the file.
            json!({
                "index": index,
                "name": line.name(),
                "controller": controller,
                "requires_python_rules": true,
            })
        })
        .collect();
    let clock = BigRational::from_float(system.clock_ghz)
        .ok_or_else(|| fail("clock_ghz", "invalid program clock"))?;
    let mut target = json!({
        "format": "cudaq-pulse.target/1",
        "written_by": "cudaq-pulse target/1",
        "system_format": system.system_format(),
        "clock_ghz": system.clock_ghz,
        "clock_ratio": ratio_json(&clock),
        "layout": system.layout,
        "sites": system.sites(),
        "zones": system.zones(),
        "carrier_count": carrier_count,
        "carrier_ids": ids,
        "qudit_frequencies_hz": frequencies,
        "readout_frequencies_hz": readouts,
        "own_carrier": system.qudits.values().next().is_some_and(|q| q.frequency == Frequency::OwnCarrier),
        "line_tones": tones,
        "line_grids": grids,
        "control_system": control,
        "calibration_definitions": system.definitions,
        "gate_calibrations": gate_rows(system)?,
        "coupling_lines": coupling,
        "move_lines": move_lines,
        "derived_numeric": {
            "qudit_frequencies_hz": derived_frequencies,
            "readout_frequencies_hz": derived_readouts,
            "line_tones": derived_tones,
        }
    });
    if system.model().neutral_atom().is_some() {
        target["simulation_model"] = json!("neutral_atom");
    }
    if !depletion.is_empty() {
        target["readout_depletion_ns"] = json!(depletion);
    }
    Ok(target)
}
