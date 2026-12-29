# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from copy import deepcopy
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.controller import DriveLine, unroll
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
    wait,
)

from tests.export_v2.plugin import canonical


@pulse.kernel(unroll_threshold=0)
def probe(a, b):
    drive_line = get_drive_line(b)
    readout_line = get_readout_line(a)
    for _ in range(2):
        for _ in range(3):
            result = readout(readout_line, square(100, 0.05))
            sync(drive_line, readout_line)
            if result:
                drive(drive_line, square(40, 0.1))
            shift_phase(drive_line.tone, -0.25)
            wait(drive_line, 20)
            sync(drive_line, readout_line)


def test_standalone_unroll_oracle():
    path = Path(__file__).parent / "fixtures" / "controller_unroll.json"
    expected = json.loads(path.read_bytes())
    system = pulse.quantum_system("transmon_surface17")
    scheduled = pulse.compile(probe, quantum_system=system).lower(*system.qudits[:2])
    structured = scheduled.export_to_controller(version=2)
    assert structured == expected["structured"]
    flat = unroll(structured)
    assert flat == expected["flat"]
    copied = unroll(flat)
    assert copied == flat
    assert copied is not flat


def test_standalone_unroll_omits_embedded_metadata():
    path = Path(__file__).parent / "fixtures" / "controller_unroll_symbols.json"
    expected = json.loads(path.read_bytes())
    structured = deepcopy(expected["structured"])
    structured["programs"] = {"embedded": expected["structured"]}
    structured["bindings"] = {"embedded": {"amplitude": 0.5}}
    assert unroll(structured) == expected["flat"]

    structured["events"][0]["body"][0]["kind"] = "invoke"
    with pytest.raises(pulse.InvalidValueError, match="cannot unroll events of kind 'invoke'"):
        unroll(structured)


def test_saved_fractional_cycles_and_opaque_metadata():
    path = Path(__file__).with_name("fixtures") / "controller_unroll_consumer.json"
    fixture = json.loads(path.read_bytes())
    flat = unroll(fixture["structured"])
    assert canonical(flat) == canonical(fixture["flat"])
    assert unroll(flat) == flat


@pytest.mark.parametrize(
    ("name", "case"),
    [
        ("controller_unroll", None),
        ("controller_unroll_classical", None),
        ("controller_unroll_sampled", None),
        ("controller_unroll_segments", None),
        ("controller_unroll_symbols", None),
        ("controller_unroll_runtime", "waveform"),
        ("controller_unroll_runtime", "frame"),
        ("controller_unroll_shared", None),
        ("controller_unroll_shared_metadata", "frame"),
        ("controller_unroll_shared_metadata", "segment"),
    ],
)
def test_native_standalone_unroll_matches_the_python_reference(name, case):
    from cudaq_pulse._native._cudaq_pulse_native import _controller_unroll_canonical

    path = Path(__file__).parent / "fixtures" / f"{name}.json"
    expected = json.loads(path.read_bytes())
    if case is not None:
        expected = expected[case]
    structured, flat = expected["structured"], expected["flat"]
    actual = _controller_unroll_canonical(structured, len(flat["events"]))
    assert actual == canonical(unroll(structured)) == canonical(flat)


FRACTIONAL_PERIODS = json.loads(
    Path(__file__).with_name("fixtures").joinpath("controller_unroll_fractional.json").read_bytes()
)


@pytest.mark.parametrize("case", FRACTIONAL_PERIODS)
def test_native_standalone_unroll_preserves_fractional_periods(case):
    from cudaq_pulse._native._cudaq_pulse_native import _controller_unroll_canonical

    path = Path(__file__).parent / "fixtures" / "controller_unroll.json"
    structured = json.loads(path.read_bytes())["structured"]
    outer = structured["events"][0]
    inner = outer["body"][0]
    if case["outer_delta"]:
        outer["period_cycles"] += case["outer_delta"]
    if case["inner_delta"]:
        inner["period_cycles"] += case["inner_delta"]
    flat = unroll(structured)
    times = [[event["start_cycles"], event["end_cycles"]] for event in flat["events"]]
    assert canonical(times) == canonical(case["times"])
    assert _controller_unroll_canonical(structured, len(flat["events"])) == canonical(flat)


def test_native_standalone_unroll_preserves_frame_updates_without_a_line():
    from cudaq_pulse._native._cudaq_pulse_native import _controller_unroll_canonical

    path = Path(__file__).parent / "fixtures" / "controller_unroll_symbols.json"
    structured = json.loads(path.read_bytes())["structured"]
    update = structured["events"][-1]
    assert update["kind"] == "frame_update"
    update["line"] = None
    flat = unroll(structured)
    assert flat["events"][-1]["qudit"] == -1
    assert _controller_unroll_canonical(structured, len(flat["events"])) == canonical(flat)


@pytest.mark.parametrize(
    ("shape", "parameters", "amplitude"),
    [
        pytest.param("square", {}, {"re": 0.125, "im": 0.0}, id="real-only"),
        pytest.param("square", {"amplitude_imag": None}, None, id="unknown-imaginary"),
        pytest.param(
            "gaussian",
            {"sigma": 2.0, "amplitude_imag": -0.25},
            {"re": 0.125, "im": -0.25},
            id="complex-gain",
        ),
    ],
)
def test_native_standalone_unroll_preserves_saved_waveform_gain(shape, parameters, amplitude):
    from cudaq_pulse._native._cudaq_pulse_native import _controller_unroll_canonical

    path = Path(__file__).parent / "fixtures" / "controller_unroll_symbols.json"
    structured = json.loads(path.read_bytes())["structured"]
    waveform = structured["waveforms"][0]
    waveform["shape"] = shape
    waveform["params"] = {"duration": 16.0, "amplitude": 0.125, **parameters}
    flat = unroll(structured)
    assert flat["events"][0]["amplitude"] == amplitude
    assert _controller_unroll_canonical(structured, len(flat["events"])) == canonical(flat)


@pulse.kernel(unroll_threshold=0)
def sampled_probe(qudit):
    line = get_drive_line(qudit)
    for _ in range(2):
        drive(line, square(8, 0.125))


def test_sampled_standalone_unroll_oracle():
    path = Path(__file__).parent / "fixtures" / "controller_unroll_sampled.json"
    expected = json.loads(path.read_bytes())
    system = pulse.quantum_system("transmon_surface17")
    scheduled = sampled_probe.lower(system.qudits[0])
    structured = scheduled.export_to_controller(version=2, sample_rate_ghz=4.0)
    assert structured == expected["structured"]
    assert unroll(structured) == expected["flat"]
    assert expected["flat"] == scheduled.export_to_controller(sample_rate_ghz=4.0)


@pulse.kernel(unroll_threshold=0)
def shared_probe(a, b):
    first = get_drive_line(a)
    second = get_drive_line(b)
    for _ in range(2):
        drive(first, square(20, 0.125))
        drive(second, square(40, 0.25))
        sync(first, second)


def test_shared_standalone_unroll_oracle():
    path = Path(__file__).parent / "fixtures" / "controller_unroll_shared.json"
    expected = json.loads(path.read_bytes())
    system = pulse.quantum_system("transmon_surface17")
    controller = pulse.Controller(drive_lines=[DriveLine([0, 1], max_concurrent_tones=2)])
    scheduled = pulse.compile(shared_probe, quantum_system=system, control_system=controller).lower(
        *system.qudits[:2]
    )
    structured = scheduled.export_to_controller(version=2)
    assert structured == expected["structured"]
    assert unroll(structured) == expected["flat"] == scheduled.export_to_controller()


@pulse.classical(max_latency_ns=5)
def decoder(measurement: pulse.Bits) -> pulse.Bits:
    return measurement


@pulse.kernel(unroll_threshold=0)
def classical_probe(a):
    drive_line = get_drive_line(a)
    readout_line = get_readout_line(a)
    for _ in range(2):
        bit = readout(readout_line, square(16, 0.125))
        answer = decoder.submit([bit]).result()
        sync(readout_line, drive_line)
        if answer[0]:
            drive(drive_line, square(16, 0.25))
        sync(readout_line, drive_line)


@pulse.classical(max_latency_ns=5)
def delay(measurement: pulse.Bits) -> float:
    return 8.0 + measurement[0]


@pulse.kernel(unroll_threshold=0)
def segmented_probe(a):
    drive_line = get_drive_line(a)
    readout_line = get_readout_line(a)
    for _ in range(8):
        bit = readout(readout_line, square(16, 0.125))
        cycles = delay.submit([bit]).result()
        wait(drive_line, cycles, bounds=(4, 40))
        drive(drive_line, square(16, 0.25))


def test_classical_standalone_unroll_oracles():
    system = pulse.quantum_system("transmon_surface17")
    for filename, kernel in [
        ("controller_unroll_classical.json", classical_probe),
        ("controller_unroll_segments.json", segmented_probe),
    ]:
        path = Path(__file__).parent / "fixtures" / filename
        expected = json.loads(path.read_bytes())
        scheduled = pulse.compile(kernel, quantum_system=system).lower(system.qudits[0])
        structured = scheduled.export_to_controller(version=2)
        assert structured == expected["structured"]
        assert unroll(structured) == expected["flat"] == scheduled.export_to_controller()


@pulse.classical(max_latency_ns=5)
def control(measurement: pulse.Bits) -> tuple[float, float]:
    return 0.125 + measurement[0] * 0.125, -0.25


@pulse.kernel(unroll_threshold=0)
def runtime_waveform(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    for _ in range(4):
        bit = readout(readout_line, square(16, 0.125))
        amplitude, _phase = control.submit([bit]).result()
        drive(drive_line, square(16, amplitude * 0.5))
        sync(readout_line, drive_line)


@pulse.kernel
def persistent_frame(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    bit = readout(readout_line, square(16, 0.125))
    amplitude, phase = control.submit([bit]).result()
    drive(drive_line, square(16, amplitude))
    shift_phase(drive_line.tone, phase)
    drive(drive_line, square(16, 0.25))
    shift_phase(drive_line.tone, phase * 2.0)


def test_runtime_waveform_and_frame_standalone_unroll_oracles():
    path = Path(__file__).parent / "fixtures" / "controller_unroll_runtime.json"
    expected = json.loads(path.read_bytes())
    system = pulse.quantum_system("transmon_surface17")
    persistent = pulse.Controller(persistent_frames=True)
    for name, kernel, controller in [
        ("waveform", runtime_waveform, None),
        ("frame", persistent_frame, persistent),
    ]:
        lowered = pulse.compile(kernel, quantum_system=system, control_system=controller).lower(
            system.qudits[0]
        )
        structured = lowered.export_to_controller(version=2)
        assert structured == expected[name]["structured"]
        assert unroll(structured) == expected[name]["flat"] == lowered.export_to_controller()


@pulse.classical(max_latency_ns=5)
def frame_values(measurement: pulse.Bits) -> tuple[float, float]:
    return 0.125 + measurement[0] * 0.125, -0.25


@pulse.classical(max_latency_ns=5)
def wait_cycles(measurement: pulse.Bits) -> float:
    return 8.0 + measurement[0]


@pulse.kernel
def shared_frame(a, b):
    first = get_drive_line(a)
    second = get_drive_line(b)
    acquire = get_readout_line(a)
    drive(first, square(16, 0.25))
    bit = readout(acquire, square(16, 0.125))
    amplitude, phase = frame_values.submit([bit]).result()
    drive(second, square(16, amplitude))
    shift_phase(second.tone, phase)
    drive(second, square(16, 0.25))
    shift_phase(second.tone, phase * 2.0)


@pulse.kernel(unroll_threshold=0)
def shared_wait(a, b):
    first = get_drive_line(a)
    second = get_drive_line(b)
    acquire = get_readout_line(a)
    for _ in range(4):
        drive(first, square(16, 0.25))
        bit = readout(acquire, square(16, 0.125))
        cycles = wait_cycles.submit([bit]).result()
        wait(second, cycles, bounds=(4, 40))
        drive(second, square(16, 0.25))
        sync(first, second)


def test_shared_frame_and_segment_standalone_unroll_oracles():
    path = Path(__file__).parent / "fixtures" / "controller_unroll_shared_metadata.json"
    expected = json.loads(path.read_bytes())
    system = pulse.quantum_system("transmon_surface17")
    for name, kernel, persistent in [
        ("frame", shared_frame, True),
        ("segment", shared_wait, False),
    ]:
        controller = pulse.Controller(
            drive_lines=[DriveLine([0, 1], max_concurrent_tones=2)],
            readout_lines=[0],
            persistent_frames=persistent,
        )
        lowered = pulse.compile(kernel, quantum_system=system, control_system=controller).lower(
            *system.qudits[:2]
        )
        structured = lowered.export_to_controller(version=2)
        assert structured == expected[name]["structured"]
        assert unroll(structured) == expected[name]["flat"] == lowered.export_to_controller()


@pulse.kernel(unroll_threshold=0)
def symbolic_probe(qudit: pulse.Qudit, amplitude: float, step: float):
    line = get_drive_line(qudit)
    for _ in range(3):
        drive(line, square(16, amplitude))
        shift_phase(line.tone, step)


@pulse.kernel(unroll_threshold=0)
def symbolic_vector_probe(qudit: pulse.Qudit, controls: list[float]):
    line = get_drive_line(qudit)
    for _ in range(3):
        drive(line, square(16, controls[0]))
        shift_phase(line.tone, controls[1])


@pytest.mark.parametrize(
    ("case", "kernel", "arguments"),
    [
        ("scalar", symbolic_probe, (0.125, -0.25)),
        ("vector", symbolic_vector_probe, ([0.125, -0.25],)),
    ],
)
def test_controller_v2_bound_symbol_writer_oracle(case, kernel, arguments):
    path = Path(__file__).parent / "fixtures" / "controller_v2_roles.json"
    fixture = json.loads(path.read_bytes())
    system = pulse.quantum_system(fixture["quantum_system"])
    scheduled = kernel.lower(system.qudits[1], *arguments)
    expected = fixture["cases"][case]["expected"]
    assert canonical(scheduled.export_to_controller(version=2)).decode() == expected


def test_bound_symbol_standalone_unroll_oracle():
    path = Path(__file__).parent / "fixtures" / "controller_unroll_symbols.json"
    expected = json.loads(path.read_bytes())
    system = pulse.quantum_system("transmon_surface17")
    scheduled = symbolic_probe.lower(system.qudits[1], 0.125, -0.25)
    structured = scheduled.export_to_controller(version=2)
    assert structured == expected["structured"]
    assert unroll(structured) == expected["flat"]


def test_offset_iteration_standalone_unroll_oracle():
    path = Path(__file__).parent / "fixtures" / "controller_unroll.json"
    program = json.loads(path.read_bytes())["structured"]
    outer = program["events"][0]
    outer["first_iteration"] = 7
    outer["body"][0]["first_iteration"] = 11
    events = unroll(program)["events"]
    assert [(events[n]["iteration"], events[n]["start_cycles"]) for n in (0, 6, 18)] == [
        ([7, 11], 0),
        ([7, 12], 160),
        ([8, 11], 480),
    ]

    outer.pop("period_cycles")
    outer["trips"] = 0
    assert unroll(program)["events"] == []
    outer["trips"] = 1
    outer["body"] = []
    outer["period_cycles"] = None
    assert unroll(program)["events"] == []
