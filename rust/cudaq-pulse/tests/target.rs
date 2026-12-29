// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use cudaq_pulse::{LineRole, Target, TargetError};
use serde_json::{Value, json};

const TARGETS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/parity/targets");
const LATTICE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/parity/targets/transmon_lattice.json"
));

fn parse(value: &Value) -> Result<Target, TargetError> {
    Target::from_json(value.to_string())
}

#[test]
fn shipped_targets_round_trip_to_python_bytes() {
    for (name, carriers) in [
        ("atom_array", 4),
        ("cat_chain", 5),
        ("transmon_lattice", 4),
        ("transmon_surface17", 17),
    ] {
        let path = Path::new(TARGETS).join(format!("{name}.json"));
        let target = Target::from_file(&path).unwrap();
        assert_eq!(target.carrier_count(), carriers, "{name}");
        assert_eq!(target.carrier_ids().len(), carriers, "{name}");
        assert_eq!(target.qudit_frequencies_hz().len(), carriers, "{name}");
        assert_eq!(target.readout_frequencies_hz().len(), carriers, "{name}");
        assert_eq!(
            target.canonical_json(),
            std::fs::read_to_string(path).unwrap(),
            "{name}"
        );
    }
}

#[test]
fn native_inputs_resolve_derived_frequencies_and_tones() {
    let mut contents: Value = serde_json::from_str(LATTICE).unwrap();
    let expected_drive = contents["qudit_frequencies_hz"][0].take();
    let expected_readout = contents["readout_frequencies_hz"][0].take();
    contents["derived_numeric"]["qudit_frequencies_hz"] =
        json!([{ "qudit": 0, "frequency_hz": expected_drive }]);
    contents["derived_numeric"]["readout_frequencies_hz"] =
        json!([{ "qudit": 0, "frequency_hz": expected_readout }]);
    let derived_tone = contents["derived_numeric"]["line_tones"][0]["frequency_hz"].as_f64();

    let target = parse(&contents).unwrap();
    assert_eq!(
        Some(target.qudit_frequencies_hz()[0]),
        expected_drive.as_f64()
    );
    assert_eq!(
        Some(target.readout_frequencies_hz()[0]),
        expected_readout.as_f64()
    );
    let tones = target.line_tones(0, LineRole::Drive).unwrap();
    assert_eq!(tones.default_transition, [0, 1]);
    assert_eq!(tones.frequencies_hz.get(&[0, 2]).copied(), derived_tone);
    assert_eq!(
        target.line_grid(0, LineRole::Drive).unwrap().sample_rate,
        [1, 1]
    );
    assert_eq!(target.schedule_settings().readout_lanes, 2);
    let written: Value = serde_json::from_str(&target.canonical_json()).unwrap();
    assert_eq!(written, contents);

    contents["derived_numeric"]["qudit_frequencies_hz"] = json!([]);
    assert!(matches!(parse(&contents), Err(TargetError::Invalid(_))));
}

#[test]
fn sparse_carriers_keep_zero_slots_for_native_builds() {
    let mut contents: Value = serde_json::from_str(LATTICE).unwrap();
    contents["carrier_count"] = json!(1);
    contents["carrier_ids"] = json!([0, 2, 3]);
    contents["layout"] = json!([3, 0]);
    contents["qudit_frequencies_hz"][1] = json!(0.0);
    contents["readout_frequencies_hz"][1] = json!(0.0);
    contents["line_tones"]
        .as_array_mut()
        .unwrap()
        .retain(|row| row["qudit"] != 1);
    contents["line_grids"]
        .as_array_mut()
        .unwrap()
        .retain(|row| row["qudit"] != 1);
    contents["derived_numeric"]["line_tones"]
        .as_array_mut()
        .unwrap()
        .retain(|row| row["qudit"] != 1);
    assert!(matches!(parse(&contents), Err(TargetError::Invalid(_))));
    contents["gate_calibrations"]
        .as_array_mut()
        .unwrap()
        .retain(|row| row["qudit"] != 1);

    let target = parse(&contents).unwrap();
    assert_eq!(target.carrier_ids(), &[0, 2, 3]);
    assert_eq!(target.carrier_count(), 1);
    assert_eq!(target.layout(), &[3, 0]);
    assert_eq!(target.qudit_frequencies_hz()[1], 0.0);
    assert_eq!(target.qudit_frequencies_hz().len(), 4);
    assert!(target.line_tones(1, LineRole::Drive).is_none());

    contents["qudit_frequencies_hz"][1] = json!(1.0);
    assert!(matches!(parse(&contents), Err(TargetError::Invalid(_))));
}

#[test]
fn rejects_unknown_version_and_mismatched_clock_ratio() {
    assert!(matches!(
        Target::from_json(r#"{"format":"cudaq-pulse.target/2"}"#),
        Err(TargetError::UnsupportedFormat(format)) if format == "cudaq-pulse.target/2"
    ));
    let mut contents: Value = serde_json::from_str(LATTICE).unwrap();
    contents["clock_ratio"] = json!([4, 2]);
    assert!(matches!(parse(&contents), Err(TargetError::Invalid(_))));
    contents["clock_ghz"] = json!(0.1);
    contents["clock_ratio"] = json!([3602879701896397_u64, 36028797018963968_u64]);
    let target = parse(&contents).unwrap();
    assert_eq!(
        target.clock_ratio(),
        ["3602879701896397", "36028797018963968"]
    );

    contents["clock_ghz"] = json!(2.0_f64.powi(-200));
    let denominator = "1606938044258990275541962092341162602522202993782792835301376";
    contents["clock_ratio"] = serde_json::from_str(&format!("[1,{denominator}]")).unwrap();
    let target = parse(&contents).unwrap();
    assert_eq!(target.clock_ratio(), ["1", denominator]);
}

#[test]
fn drive_bounds_match_python_on_controllers_and_drive_lines() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/target_drive_bounds.json"
    ))
    .unwrap();
    let original: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/controller-resources.target.json"
    ))
    .unwrap();
    let controller = "control_system.controllers[0].limits";
    for (key, cases) in fixture.as_object().unwrap() {
        for (group, accepted) in [("valid", true), ("invalid", false)] {
            for value in cases[group].as_array().unwrap() {
                for is_line in [false, true] {
                    let mut document = original.clone();
                    let limits = &mut document["control_system"]["controllers"][0]["limits"];
                    let path = if is_line {
                        limits["drive_lines"][0] = json!({"qudit": 0});
                        limits["drive_lines"][0][key] = value.clone();
                        format!("{controller}.drive_lines[0].{key}")
                    } else {
                        limits[key] = value.clone();
                        format!("{controller}.{key}")
                    };
                    let result = parse(&document);
                    if accepted {
                        assert!(result.is_ok(), "{path} = {value}: {result:?}");
                    } else {
                        assert!(
                            matches!(result, Err(TargetError::Invalid(ref message)) if message.contains(&path)),
                            "{path} = {value}: {result:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn controller_timing_fields_are_validated_at_target_load() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/target_controller_timing.json"
    ))
    .unwrap();
    let mut original: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/systems/controller-resources.target.json"
    ))
    .unwrap();
    let path = "/control_system/controllers/0";
    let row = original.pointer_mut(path).unwrap();
    for (key, value) in fixture["exported"].as_object().unwrap() {
        row[key] = value.clone();
    }
    for (key, value) in fixture["settings"].as_object().unwrap() {
        row["limits"][key] = value.clone();
    }
    parse(&original).unwrap();

    let mut legacy = original.clone();
    let legacy_row = legacy.pointer_mut(path).unwrap().as_object_mut().unwrap();
    for key in fixture["exported"].as_object().unwrap().keys() {
        legacy_row.remove(key);
    }
    legacy_row
        .get_mut("limits")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("cycles_per_timestep");
    parse(&legacy).unwrap();

    let mut wide_ratio = original.clone();
    let ratio: Value = serde_json::from_str("[1,18446744073709551616]").unwrap();
    wide_ratio.pointer_mut(path).unwrap()["clock_ratio"] = ratio.clone();
    let readback: Value =
        serde_json::from_str(&parse(&wide_ratio).unwrap().canonical_json()).unwrap();
    assert_eq!(readback.pointer(path).unwrap()["clock_ratio"], ratio);

    let rejected = |parts: &str, value: &Value| {
        let mut document = original.clone();
        *document.pointer_mut(&format!("{path}{parts}")).unwrap() = value.clone();
        let field = parts.rsplit('/').next().unwrap();
        let error = parse(&document).unwrap_err();
        assert!(
            matches!(&error, TargetError::Invalid(message)
                if message.contains("control_system.controllers[0]") && message.contains(field)),
            "{parts} = {value}: {error}"
        );
    };
    for (key, cases) in fixture["physical"].as_object().unwrap() {
        for value in cases["invalid"].as_array().unwrap() {
            rejected(&format!("/limits/{key}"), value);
        }
        for value in cases["valid"].as_array().unwrap() {
            let mut document = original.clone();
            document.pointer_mut(path).unwrap()["limits"][key] = value.clone();
            assert!(parse(&document).is_ok(), "{key} = {value}");
        }
    }
    for value in fixture["physical"]["cycles_per_timestep"]["invalid"]
        .as_array()
        .unwrap()
    {
        rejected("/grid_cycles", value);
    }
    for key in ["clock_ratio", "sample_rate", "samples_per_controller_cycle"] {
        for value in fixture["invalid_ratios"].as_array().unwrap() {
            rejected(&format!("/{key}"), value);
        }
    }
    rejected("/limits", &json!([]));
    rejected("", &json!(false));
}

#[test]
fn canonical_json_uses_python_number_spelling_and_ascii_escapes() {
    let mut contents: Value = serde_json::from_str(LATTICE).unwrap();
    contents["calibration_definitions"]["µ 😀"] = json!("\n\u{7f}");
    contents["float_example"] = serde_json::from_str(
        "[1e16,1e-5,1.0,1e-4,-0.0,1e+100,4.94e-324,-887777373534812.25,2139774337014592.25]",
    )
    .unwrap();
    let target = parse(&contents).unwrap();
    let json = target.canonical_json();
    assert!(json.contains(concat!(
        r#""float_example":[1e+16,1e-05,1.0,0.0001,-0.0,1e+100,5e-324,"#,
        "-887777373534812.2,2139774337014592.2]"
    )));
    assert!(json.contains(r#""\u00b5 \ud83d\ude00":"\n\u007f""#));
    assert!(json.is_ascii());
}
