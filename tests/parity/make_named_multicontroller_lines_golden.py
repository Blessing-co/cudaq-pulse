# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Rust's named-line test target and expected controller-local times from Python."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export as export_target
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.quantum_systems.base import PhysicalQudit


@pulse.kernel
def operate():
    a = get_drive_line(line="left")
    b = get_drive_line(line="right")
    r0 = get_readout_line(line="capture_left")
    r1 = get_readout_line(line="capture_right")
    drive(a, square(40, 0.01))
    drive(b, square(60, 0.02))
    readout(r0, square(18, 0.03))
    readout(r1, square(22, 0.04))


def configuration_fixture():
    control = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                clock_ghz=2.0,
                drive_lines=[DriveLine(0, name="left")],
                readout_lines=[ReadoutLine(0, name="capture_left")],
            ),
            pulse.Controller(
                clock_ghz=1.0,
                drive_lines=[DriveLine(1, name="right")],
                readout_lines=[ReadoutLine(1, name="capture_right")],
            ),
        ],
        reference_clock_ghz=1.0,
    )
    system = pulse.quantum_system(
        name="Named lines on two controllers",
        clock_ghz=2.0,
        qudits={
            index: PhysicalQudit(index, 5.0e9 + index * 1.0e8, 50.0, 30.0, anharmonicity_hz=-2.0e8)
            for index in (0, 1)
        },
        control_system=control,
    )
    program = pulse.compile(operate, quantum_system=system).lower()
    details = sorted(
        (controller, event.kind, event.qudit, event.duration_cycles)
        for controller in (0, 1)
        for event in program.detail(controller=controller).events
        if getattr(event, "kind", None) in ("drive", "readout")
    )
    target = export_target(system, control)
    data = {"target": target, "details": details}
    return data


def main():
    Path(__file__).with_name("named_multicontroller_lines.json").write_text(
        json.dumps(configuration_fixture(), indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
