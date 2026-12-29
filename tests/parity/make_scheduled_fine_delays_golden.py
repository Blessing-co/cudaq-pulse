# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture exact scheduled fine delays for drive and readout lines in Python."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export as export_target
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.quantum_systems import PhysicalQudit

GOLDEN = Path(__file__).with_name("scheduled_fine_delays.json")


@pulse.kernel
def delayed_io(q):
    drive(get_drive_line(q), square(40, 0.01))
    readout(get_readout_line(q), square(40, 0.02))


def fixture():
    coarse = pulse.Controller(
        clock_ghz=1.0,
        drive_lines=[DriveLine(0, delay_ns=1.0), 1],
        readout_lines=[0, ReadoutLine(1, delay_ns=2.0)],
    )
    fine = pulse.Controller(
        clock_ghz=1.0,
        max_fine_delay_ns=0.375,
        fine_delay_step_ns=0.125,
        drive_lines=[DriveLine(0, delay_ns=0.125), DriveLine(1, delay_ns=1.0)],
        readout_lines=[ReadoutLine(0, delay_ns=1.25), ReadoutLine(1, delay_ns=0.02)],
    )
    mixed = pulse.ControlSystem(
        reference_clock_ghz=0.25,
        controllers=[
            pulse.Controller(
                clock_ghz=1.0,
                max_fine_delay_ns=0.375,
                fine_delay_step_ns=0.125,
                drive_lines=[DriveLine(0, delay_ns=0.125)],
                readout_lines=[ReadoutLine(1, delay_ns=0.02)],
            ),
            pulse.Controller(
                clock_ghz=0.5,
                max_fine_delay_ns=0.375,
                fine_delay_step_ns=0.125,
                drive_lines=[DriveLine(1, delay_ns=2.0)],
                readout_lines=[ReadoutLine(0, delay_ns=2.25)],
            ),
        ],
    )
    cases = {
        "plain": None,
        "coarse": pulse.ControlSystem(controllers=[coarse]),
        "fine": pulse.ControlSystem(controllers=[fine]),
        "mixed": mixed,
    }
    result = {}
    for name, control in cases.items():
        system = pulse.quantum_system(
            name="Scheduled fine delays",
            clock_ghz=2.0,
            qudits={
                index: PhysicalQudit(index, 5e9, 50.0, 30.0, anharmonicity_hz=-2e8)
                for index in (0, 1)
            },
            control_system=control,
        )
        program = pulse.compile(delayed_io, quantum_system=system).lower(system.qudits[0])
        delays = (program._generic or program).fine_delays
        target = export_target(system, control)
        result[name] = {
            "control_system": target["control_system"],
            "line_grids": target["line_grids"],
            "fine_delays": (
                None
                if delays is None
                else [[role, q, ns] for (role, q), ns in sorted(delays.items())]
            ),
        }
    return result


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), indent=2) + "\n", encoding="utf-8")
