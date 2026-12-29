# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the Python scheduled clock plan and its target metadata."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export as export_target
from cudaq_pulse.quantum_systems import PhysicalQudit


@pulse.kernel
def use_clocks(q):
    output = get_drive_line(q)
    probe = get_readout_line(q)
    drive(output, square(40, 0.01))
    readout(probe, square(40, 0.02))


def capture(clocks):
    if clocks is None:
        return None
    controllers = clocks.controllers
    names = [clock.name for clock in controllers]
    skew = {name: i + 2 for i, name in enumerate(names)}
    return {
        "program_ghz": clocks.program_ghz,
        "reference_clock_ghz": clocks.reference_clock_ghz,
        "readout_latency_cycles": clocks.readout_latency_cycles,
        "lcm": clocks.lcm,
        "controllers": [
            {
                "name": clock.name,
                "clock_ghz": clock.clock_ghz,
                "ratio": list(clock.ratio.as_integer_ratio()),
                "grid_cycles": clock.grid,
                "own_cycles": [clock.own(cycles) for cycles in (-5, -1, 0, 1, 5)],
            }
            for clock in controllers
        ],
        "owners": (
            None
            if clocks.owners is None
            else [[role, qudit, owner] for (role, qudit), owner in sorted(clocks.owners.items())]
        ),
        "placements": [
            [role, qudit, clocks.controller_of(role, qudit).name, clocks.grid_of(role, qudit)]
            for role in ("drive", "readout")
            for qudit in (-1, 0, 1, 2)
        ],
        "uncertainty": clocks.start_uncertainty_ns(),
        "skewed_uncertainty": clocks.start_uncertainty_ns(skew),
        "budget": clocks.budget_uncertainty_ns(names[0], names[-1], skew),
    }


def fixture():
    first = pulse.Controller(
        model="fast", clock_ghz=1.0, drive_lines=[0], readout_lines=[1], feedback_latency_cycles=3
    )
    second = pulse.Controller(
        model="slow", clock_ghz=0.5, drive_lines=[1], readout_lines=[0], feedback_latency_cycles=2
    )
    cases = {
        "plain": None,
        "unit_grid": pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])]
        ),
        "single": pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    model="fast converter",
                    clock_ghz=2.4,
                    cycles_per_timestep=3,
                    sample_rate_ghz=1.0,
                    drive_lines=[0, 1],
                    readout_lines=[0, 1],
                    feedback_latency_cycles=7,
                )
            ],
            reference_clock_ghz=0.4,
        ),
        "mixed": pulse.ControlSystem(controllers=[first, second]),
        "mixed_reference": pulse.ControlSystem(
            controllers=[first, second], reference_clock_ghz=0.25
        ),
        "reference_only": pulse.ControlSystem(reference_clock_ghz=0.5),
    }
    result = {}
    for name, control in cases.items():
        system = pulse.quantum_system(
            name="Scheduled controller clock plan",
            clock_ghz=2.0,
            qudits={
                index: PhysicalQudit(index, 5e9, 50.0, 30.0, anharmonicity_hz=-2e8)
                for index in (0, 1)
            },
            control_system=control,
        )
        program = pulse.compile(use_clocks, quantum_system=system).lower(system.qudits[0])
        clocks = (program._generic or program).clocks
        target = export_target(system, control)
        result[name] = {
            "control_system": target["control_system"],
            "line_grids": target["line_grids"],
            "clocks": capture(clocks),
        }
    return result


if __name__ == "__main__":
    Path(__file__).with_name("scheduled_clocks.json").write_text(
        json.dumps(fixture(), indent=2) + "\n", encoding="utf-8"
    )
