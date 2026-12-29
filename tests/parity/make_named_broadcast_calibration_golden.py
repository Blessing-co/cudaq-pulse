# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture two distinct calibrated broadcast outputs with the same carriers."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine, sample_waveform
from cudaq_pulse.quantum_systems.base import DragPulse, PhysicalQudit


@pulse.kernel
def play_placements(q):
    red = get_drive_line(line="red")
    blue = get_drive_line(q, line="blue")
    drive(red, red.get_calibration(pulse.gates.X))
    sync(red, blue)
    drive(blue, blue.get_calibration(pulse.gates.Y90))


@pulse.kernel
def require_shared_calibration():
    beam = get_drive_line(line="red")
    drive(beam, beam.get_calibration(pulse.gates.X))


@pulse.kernel
def expand_named_drives():
    first, second = get_drive_line(line="dual")
    solo = get_drive_line(line="solo")
    drive(first, square(40, 0.01))
    drive(second, square(60, 0.02))
    drive(solo, square(20, 0.03))


def control_system(lines):
    return pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=lines, readout_lines=[0, 1])]
    )


def drive_events(program):
    events = []
    for event in program.export_to_controller(version=1)["events"]:
        if event["kind"] != "drive":
            continue
        samples = sample_waveform(event["waveform"], event["duration_cycles"], 1)
        center = samples[len(samples) // 2]
        events.append(
            {
                "line": event["line"],
                "qudits": event["qudits"],
                "duration_cycles": event["duration_cycles"],
                "frequency_hz": event["frequency_hz"],
                "center": [float(center.real), float(center.imag)],
            }
        )
    return events


def fallback_system(control, amplitudes):
    return pulse.quantum_system(
        name="Broadcast calibration consensus",
        qudits={
            index: PhysicalQudit(
                index,
                4.2e9,
                50.0,
                30.0,
                anharmonicity_hz=-2.0e8,
                calibrations={
                    pulse.gates.X: DragPulse(duration_ns=24.0, sigma_ns=6.0, amplitude=amplitude),
                },
            )
            for index, amplitude in enumerate(amplitudes)
        },
        control_system=control,
    )


def fixture():
    red = DriveLine(
        [0, 1],
        broadcast=True,
        name="red",
        frequency_hz=4.2e9,
        calibrations={
            pulse.gates.X: DragPulse(duration_ns=24.0, sigma_ns=6.0, amplitude=0.17),
        },
    )
    blue = DriveLine(
        [0, 1],
        broadcast=True,
        name="blue",
        frequency_hz=4.4e9,
        calibrations={
            pulse.gates.X90: DragPulse(duration_ns=40.0, sigma_ns=10.0, amplitude=0.23),
        },
    )
    control = control_system([red, blue])
    system = pulse.quantum_system("transmon_surface17", layout=[0, 1], control_system=control)
    result = pulse.compile(play_placements, quantum_system=system).lower(system.qudits[1])
    events = drive_events(result)
    fallback = control_system([DriveLine([0, 1], broadcast=True, name="red", frequency_hz=4.2e9)])
    consistent = fallback_system(fallback, (0.12, 0.12))
    inconsistent = fallback_system(fallback, (0.12, 0.16))
    shared_result = pulse.compile(require_shared_calibration, quantum_system=consistent).lower()
    try:
        pulse.compile(require_shared_calibration, quantum_system=inconsistent).lower()
    except pulse.CompilationError as error:
        assert "do not publish one and the same" in str(error), str(error)
    else:
        raise AssertionError("expected inconsistent qudit calibrations to be rejected")

    shared = pulse.Controller(
        drive_lines=[
            DriveLine([1, 0], name="dual", max_concurrent_tones=2),
            DriveLine(2, name="solo"),
        ],
        readout_lines=[0, 1, 2],
    )
    system = pulse.quantum_system(
        "transmon_surface17",
        layout=[0, 1, 2],
        control_system=pulse.ControlSystem(controllers=[shared]),
    )
    expansion_result = pulse.compile(expand_named_drives, quantum_system=system).lower()
    return {
        "whole_drive_lines": shared.as_dict()["drive_lines"],
        "whole_durations": {
            event.qudit: event.duration_cycles
            for event in expansion_result.detail().events
            if getattr(event, "kind", None) == "drive"
        },
        "drive_lines": control.controllers[0].as_dict()["drive_lines"],
        "events": events,
        "consistent_system": consistent.as_dict(),
        "consistent_events": drive_events(shared_result),
        "inconsistent_system": inconsistent.as_dict(),
    }


if __name__ == "__main__":
    Path(__file__).with_name("named_broadcast_calibration.json").write_text(
        json.dumps(fixture(), indent=2) + "\n", encoding="utf-8"
    )
