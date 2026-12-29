# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture two-controller clock, placement, and feedback behavior."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.quantum_systems import PhysicalQudit


@pulse.kernel
def feedback(first, second):
    r = get_readout_line(first)
    d = get_drive_line(second)
    result = readout(r, square(16, 0.05))
    sync(r, d)
    if result:
        drive(d, square(24, 0.1))


def case(reference):
    fast = pulse.Controller(
        model="Fast",
        clock_ghz=2.0,
        drive_lines=[0],
        readout_lines=[0],
        feedback_latency_cycles=3,
        peer_latency_cycles={1: 5},
        clock_skew_cycles=1,
    )
    slow = pulse.Controller(
        model="Slow",
        clock_ghz=1.0,
        drive_lines=[DriveLine(1, delay_ns=2.0)],
        readout_lines=[1],
        cycles_per_timestep=2,
        sample_rate_ghz=1.0,
        feedback_latency_cycles=2,
        peer_latency_cycles=3,
        clock_skew_cycles=2,
    )
    control = pulse.ControlSystem(
        controllers=[fast, slow],
        links={
            "shared": pulse.Link(controllers=[fast, slow]),
            "local": pulse.Link(per_controller=True),
        },
        reference_clock_ghz=reference,
    )
    system = pulse.quantum_system(
        name="two_controllers",
        qudits={
            i: PhysicalQudit(i, 5e9 + i * 1e8, 0.0, 0.0, anharmonicity_hz=-3e8) for i in range(2)
        },
        control_system=control,
    )
    program = pulse.compile(feedback, quantum_system=system, schedule="asap").lower(*system.qudits)
    target = export(system)
    data = system.as_dict()
    data.pop("clock_ghz", None)
    data.pop("written_by", None)
    return {
        "system": data,
        "clock_ghz": target["clock_ghz"],
        "control": target["control_system"],
        "line_grids": target["line_grids"],
        "schedule": [
            [event.kind, event.line, event.qudit, event.start_cycles, event.duration_cycles]
            for event in program.schedule
        ],
    }


def configuration_fixture():
    return {"shared_clock": case(1.0), "independent_clocks": case(None)}


if __name__ == "__main__":
    Path(__file__).with_name("multi_controller_system.json").write_text(
        json.dumps(configuration_fixture(), indent=2) + "\n", encoding="utf-8"
    )
