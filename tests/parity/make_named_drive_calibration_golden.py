# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture named drive playback using local calibration and qudit fallback."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine, sample_waveform
from cudaq_pulse.quantum_systems.base import DragPulse, VirtualZ


@pulse.kernel
def calibrated_drive(q):
    line = get_drive_line(q, line="ef")
    drive(line, line.get_calibration(pulse.gates.Y90))
    drive(line, line.get_calibration(pulse.gates.Z))
    drive(line, line.get_calibration(pulse.gates.X90, transition=(0, 1)))


def fixture():
    line = DriveLine(
        0,
        name="ef",
        transition=(1, 2),
        calibrations={
            pulse.gates.X: DragPulse(duration_ns=40.0, sigma_ns=10.0, amplitude=0.2),
            pulse.gates.Z: VirtualZ(phase_rad=0.25),
        },
    )
    area_line = DriveLine(
        0,
        name="ef",
        transition=(0, 2),
        amplitude_scale_rad_per_ns=0.08,
        calibrations={
            pulse.gates.X: DragPulse(
                duration_ns=40.0, sigma_ns=10.0, beta_ns=0.7, phase_rad=-0.2, area_rad=0.35
            ),
        },
    )
    output = []
    for lines in ([0, line], [line], [0, area_line]):
        controller = pulse.Controller(drive_lines=lines, readout_lines=[0])
        system = pulse.quantum_system(
            "transmon_surface17",
            layout=[0],
            control_system=pulse.ControlSystem(controllers=[controller]),
        )
        program = pulse.compile(calibrated_drive, quantum_system=system).lower(system.qudits[0])
        events = []
        for event in program.detail().events:
            if event.kind != "drive":
                continue
            samples = sample_waveform(event.waveform, event.duration_cycles, 1)
            center = samples[len(samples) // 2]
            events.append(
                {
                    "duration_cycles": event.duration_cycles,
                    "frequency_hz": event.frequency_hz,
                    "phase_rad": event.phase_rad,
                    "center": [float(center.real), float(center.imag)],
                }
            )
        output.append({"drive_lines": controller.as_dict()["drive_lines"], "pulses": events})
    return output


if __name__ == "__main__":
    Path(__file__).with_name("named_drive_calibration.json").write_text(
        json.dumps(fixture(), indent=2) + "\n", encoding="utf-8"
    )
