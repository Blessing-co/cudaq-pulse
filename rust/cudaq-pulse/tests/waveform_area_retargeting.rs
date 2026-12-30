// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use std::{collections::BTreeMap, error::Error, f64::consts::PI};

use cudaq_pulse::{
    AreaEnvelope, AreaLength, AreaSelection, Argument, BuildError, CompileOptions, LineRole, Param,
    Scheduled, compile,
    export::{ExportOptions, Waveform, sample_waveform},
    kernel,
    system::QuantumSystem,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    sample_indices: Vec<usize>,
    retargeted: Vec<Run>,
    named_system: serde_json::Value,
    named: Vec<Pulse>,
    retargeted_shapes: Vec<Pulse>,
    retargeted_sampled_shapes: Vec<Pulse>,
    readout_tone_frequencies: Vec<f64>,
    expanded: Vec<Pulse>,
    rejected: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Run {
    area: f64,
    pulses: Vec<Pulse>,
}

#[derive(Deserialize)]
struct Pulse {
    duration: i64,
    frequency_hz: f64,
    re: Vec<f64>,
}

#[derive(Deserialize)]
struct Drive {
    duration_cycles: i64,
    frequency_hz: f64,
    waveform: Waveform,
}

fn fixture() -> serde_json::Result<Fixture> {
    serde_json::from_str(include_str!(
        "../../../tests/parity/waveform_area_retargeting.json"
    ))
}

#[kernel]
fn retarget() {
    let carrier = qudit(0)?;
    let mut line = drive_line(&carrier)?;
    let alternate = transition_tone(&carrier, LineRole::Drive, [1, 2])?;
    let area = Param::<f64>::new(0, "area");
    let waveform = area_pulse_with_tone(
        &line,
        alternate,
        AreaEnvelope::Gaussian,
        AreaLength::Fixed(40.into()),
        area.expr(),
    )?;
    drive(&mut line, waveform)?;
    drive_with_tone(&mut line, waveform, alternate)?;
    let scaled = wf_scale(wf_neg(waveform)?, 0.5)?;
    drive(&mut line, scaled)?;
    let combined = wf_add(
        gaussian_area_with_sigma(&line, 40, 10.0, 0.75)?,
        gaussian_area_with_sigma(&line, 40, 10.0, 0.25)?,
    )?;
    drive_with_tone(&mut line, combined, alternate)?;
}

#[kernel]
fn named() {
    let carrier = qudit(0)?;
    let source = drive_line_named(&carrier, "ge")?;
    let mut destination = drive_line_named(&carrier, "ef")?;
    let waveform = gaussian_area_with_sigma(&source, 40, 10.0, 0.5)?;
    drive(&mut destination, waveform)?;
}

#[kernel]
fn retarget_shape(envelope: AreaEnvelope) {
    let carrier = qudit(0)?;
    let mut line = drive_line(&carrier)?;
    let alternate = transition_tone(&carrier, LineRole::Drive, [1, 2])?;
    let waveform = area_pulse_with_tone(
        &line,
        alternate,
        envelope,
        AreaLength::Fixed(40.into()),
        0.5,
    )?;
    drive(&mut line, waveform)?;
    drive_with_tone(&mut line, waveform, alternate)?;
}

#[kernel]
fn explicit_readout_tone() {
    let carrier = qudit(0)?;
    let mut line = readout_line(&carrier)?;
    readout(&mut line, square(100, 0.1)?)?;
    shift_frequency(line.tone(), 2e6)?;
    // Python's line.tones[(0, 1)] refers to this same frame.
    let tone = line.tone();
    readout_with_tone(&mut line, square(100, 0.1)?, tone)?;
}

fn sample_shape(time: f64) -> f64 {
    0.25 + time / 160.0
}

#[kernel]
fn retarget_sampled_shapes() {
    let carrier = qudit(0)?;
    let mut line = drive_line(&carrier)?;
    let alternate = transition_tone(&carrier, LineRole::Drive, [1, 2])?;
    let selection = AreaSelection {
        qudit: None,
        tone: Some(alternate),
    };
    let square = gaussian_square_area_with_shape_on(&line, selection, 40, 5.0, 20, 0.5)?;
    let ramp = tanh_ramp_area_with_sigma_on(&line, selection, 40, 7.0, 0.5)?;
    let sampled = custom_area_on(&line, selection, 40, sample_shape, 0.5)?;
    let samples = custom_samples_area_on(&line, selection, &[0.5; 40], None, 0.5)?;
    let drag = drag_area_with_shape_on(&line, selection, 40, 10.0, 0.25, 0.5)?;
    drive(&mut line, square)?;
    drive_with_tone(&mut line, square, alternate)?;
    drive(&mut line, ramp)?;
    drive_with_tone(&mut line, ramp, alternate)?;
    drive(&mut line, sampled)?;
    drive_with_tone(&mut line, sampled, alternate)?;
    drive(&mut line, samples)?;
    drive_with_tone(&mut line, samples, alternate)?;
    drive(&mut line, drag)?;
    drive_with_tone(&mut line, drag, alternate)?;
}

#[kernel]
fn expanded_feedback(wrong: bool) {
    let carrier = qudit(0)?;
    let mut line = drive_line(&carrier)?;
    let mut waveform = gaussian_area_with_sigma(&line, 40, 10.0, 1.0)?;
    for _ in 0..9 {
        waveform = wf_neg(waveform)?;
        drive(&mut line, waveform)?;
    }
    if wrong {
        let mut destination = drive_line(&qudit(1)?)?;
        drive(&mut destination, waveform)?;
    } else {
        let alternate = transition_tone(&carrier, LineRole::Drive, [1, 2])?;
        drive_with_tone(&mut line, waveform, alternate)?;
    }
}

fn check_pulses(
    program: &Scheduled,
    options: &ExportOptions<'_>,
    indices: &[usize],
    expected: &[Pulse],
) -> Result<(), Box<dyn Error>> {
    let document: serde_json::Value = serde_json::from_slice(&program.export_v1(options, None)?)?;
    let drives = document["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|event| event["kind"] == "drive")
        .map(|event| serde_json::from_value::<Drive>(event.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(drives.len(), expected.len());
    for (drive, expected) in drives.into_iter().zip(expected) {
        assert_eq!(drive.duration_cycles, expected.duration);
        assert!((drive.frequency_hz - expected.frequency_hz).abs() < 1e-5);
        let samples = sample_waveform(&drive.waveform, drive.duration_cycles, 1, 1)?;
        assert_eq!(indices.len(), expected.re.len());
        for (&index, &expected) in indices.iter().zip(&expected.re) {
            let observed = samples.re[index];
            assert!(
                (observed - expected).abs() < 1e-12,
                "sample {index}: {observed} vs {expected}"
            );
        }
    }
    Ok(())
}

#[test]
fn tone_and_same_carrier_named_line_retargeting_match_python() -> Result<(), Box<dyn Error>> {
    let fixture = fixture()?;
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let target = system.target()?;
    let export = ExportOptions::new(system.name(), &target);
    let kernel = retarget(&target)?;
    let compiled = compile(&kernel, &CompileOptions::default())?;
    for run in fixture.retargeted {
        let program = compiled.lower(&[Argument::Float(run.area)])?;
        check_pulses(&program, &export, &fixture.sample_indices, &run.pulses)?;
    }

    let system = QuantumSystem::from_dict(&fixture.named_system)?;
    let target = system.target()?;
    let kernel = named(&target)?;
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let export = ExportOptions::new(system.name(), &target);
    check_pulses(&program, &export, &fixture.sample_indices, &fixture.named)?;
    Ok(())
}

#[test]
fn area_envelope_family_uses_the_selected_transition_tone() -> Result<(), Box<dyn Error>> {
    let fixture = fixture()?;
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let target = system.target()?;
    let export = ExportOptions::new(system.name(), &target);
    let shapes = [
        AreaEnvelope::Square,
        AreaEnvelope::Cosine,
        AreaEnvelope::TanhRamp,
    ];
    assert_eq!(fixture.retargeted_shapes.len(), shapes.len() * 2);
    for (shape, expected) in shapes
        .into_iter()
        .zip(fixture.retargeted_shapes.as_chunks::<2>().0)
    {
        let kernel = retarget_shape(&target, shape)?;
        let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
        check_pulses(&program, &export, &fixture.sample_indices, expected)?;
    }
    Ok(())
}

#[test]
fn explicit_readout_tone_shares_the_resonator_frame() -> Result<(), Box<dyn Error>> {
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let target = system.target()?;
    let kernel = explicit_readout_tone(&target)?;
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let export = ExportOptions::new(system.name(), &target);
    let document: serde_json::Value = serde_json::from_slice(&program.export_v1(&export, None)?)?;
    let frequencies: Vec<_> = document["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|event| event["kind"] == "readout")
        .map(|event| event["frequency_hz"].as_f64().unwrap())
        .collect();
    assert_eq!(frequencies, fixture()?.readout_tone_frequencies);
    Ok(())
}

#[test]
fn shaped_and_sampled_areas_use_the_selected_transition() -> Result<(), Box<dyn Error>> {
    let fixture = fixture()?;
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let target = system.target()?;
    let kernel = retarget_sampled_shapes(&target)?;
    let programme = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let export = ExportOptions::new(system.name(), &target);
    check_pulses(
        &programme,
        &export,
        &fixture.sample_indices,
        &fixture.retargeted_sampled_shapes,
    )
}

#[test]
fn expanded_waveform_feedback_preserves_area_intent() -> Result<(), Box<dyn Error>> {
    let fixture = fixture()?;
    let system = QuantumSystem::from_spec("transmon_surface17")?;
    let target = system.target()?;
    let export = ExportOptions::new(system.name(), &target);
    let compiled = compile(
        &expanded_feedback(&target, false)?,
        &CompileOptions::default(),
    )?;
    assert!(!compiled.mlir()?.contains("scf.for"));
    let program = compiled.lower(&[])?;
    check_pulses(
        &program,
        &export,
        &fixture.sample_indices,
        &fixture.expanded,
    )?;
    assert_eq!(fixture.rejected["expanded_feedback"], "wrong_argument");
    assert!(matches!(
        expanded_feedback(&target, true),
        Err(BuildError::InvalidInput(message)) if message.contains("reaching all its physical carriers")
    ));
    Ok(())
}

#[kernel]
fn wrong_carrier() {
    let source = drive_line(&qudit(0)?)?;
    let mut destination = drive_line(&qudit(1)?)?;
    let waveform = gaussian_area_with_sigma(&source, 40, 10.0, 1.0)?;
    drive(&mut destination, waveform)?;
}

#[kernel]
fn mixed() {
    let carrier = qudit(0)?;
    let mut line = drive_line(&carrier)?;
    let waveform = wf_add(
        gaussian_area_with_sigma(&line, 40, 10.0, 1.0)?,
        gaussian(40, 0.1, 10.0)?,
    )?;
    let alternate = transition_tone(&carrier, LineRole::Drive, [1, 2])?;
    drive_with_tone(&mut line, waveform, alternate)?;
}

#[kernel]
fn selected_wrong_carrier() {
    let carrier = qudit(0)?;
    let source = drive_line(&carrier)?;
    let mut probe = readout_line(&carrier)?;
    let mut destination = drive_line(&qudit(1)?)?;
    let command = readout(&mut probe, square(16, 0.05)?)?;
    let area = gaussian_area_with_sigma(&source, 40, 10.0, 1.0)?;
    let plain = gaussian(40, 0.1, 10.0)?;
    let selected = select_waveform(command, area, plain)?;
    drive(&mut destination, selected)?;
}

#[kernel]
fn wrong_readout() {
    let carrier = qudit(0)?;
    let drive = drive_line(&carrier)?;
    let mut read = readout_line(&carrier)?;
    let waveform = gaussian_area_with_sigma(&drive, 40, 10.0, 1.0)?;
    readout(&mut read, waveform)?;
}

#[kernel]
fn ceiling() {
    let carrier = qudit(0)?;
    let mut line = drive_line(&carrier)?;
    let alternate = transition_tone(&carrier, LineRole::Drive, [1, 2])?;
    let waveform = area_pulse_with_tone(
        &line,
        alternate,
        AreaEnvelope::Gaussian,
        AreaLength::PeakCeiling(0.1),
        PI,
    )?;
    drive(&mut line, wf_neg(waveform)?)?;
}

#[test]
fn invalid_area_retargeting_is_rejected_during_recording() -> Result<(), Box<dyn Error>> {
    let fixture = fixture()?;
    let target = QuantumSystem::from_spec("transmon_surface17")?.target()?;
    for (case, error, diagnostic) in [
        (
            "wrong_carrier",
            wrong_carrier(&target).err(),
            "reaching all its physical carriers",
        ),
        ("mixed", mixed(&target).err(), "mixed terms or rates"),
        (
            "selected_wrong_carrier",
            selected_wrong_carrier(&target).err(),
            "reaching all its physical carriers",
        ),
        (
            "wrong_readout",
            wrong_readout(&target).err(),
            "only play on a drive line",
        ),
        (
            "ceiling",
            ceiling(&target).err(),
            "exceed its amplitude ceiling",
        ),
    ] {
        assert_eq!(fixture.rejected[case], "wrong_argument");
        assert!(
            matches!(error, Some(BuildError::InvalidInput(message)) if message.contains(diagnostic)),
            "{case}: {error:?}",
        );
    }
    Ok(())
}
