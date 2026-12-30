# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the timing and tone of coupling-idle fills from Python."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.controller import _AMPLITUDES, _PARAMETERS, CouplingLine
from cudaq_pulse.ops import (
    drive,
    get_coupling_line,
    get_drive_line,
    shift_phase,
    square,
    sync,
)
from cudaq_pulse.quantum_systems.cat import pump_fill

GOLDEN = Path(__file__).with_name("cat_pump_idle.json")


@pulse.kernel
def host(storage, buffer, other, busy: bool, continuing: bool):
    storage_line = get_drive_line(storage)
    other_line = get_drive_line(other)
    if continuing:
        coupling = get_coupling_line(storage, buffer)
        sync(storage_line, coupling)
        drive(coupling, square(32, 0.5), tone=coupling.tone)
        shift_phase(coupling.tone, 0.25)
        sync(storage_line, coupling)
    if busy:
        buffer_line = get_drive_line(buffer)
        sync(storage_line, other_line, buffer_line)
        drive(buffer_line, square(32, 0.2))
    else:
        sync(storage_line, other_line)
    drive(other_line, square(64, 0.1))
    sync(storage_line, other_line)
    if continuing:
        sync(storage_line, coupling)
        drive(coupling, square(32, 0.5), tone=coupling.tone)
        sync(storage_line, coupling)


def fixture():
    system = pulse.systems.cat_chain(2)
    storage, buffer, other = [system.qudits[index] for index in (0, 1, 2)]
    compiled = pulse.compile(host, quantum_system=system, schedule="asap")
    references = {}
    for name, busy, continuing, pump in (
        ("new_resources", False, False, 1.0),
        ("busy_buffer", True, False, 1.0),
        ("continued_tone", False, True, 1.0),
        ("half_pump", False, False, 0.5),
    ):
        rule = pulse.IdleReplacement(
            pump_fill(system, pump=pump),
            threshold=16,
            qudits=[storage],
            leading=True,
            trailing=True,
        )
        scheduled = compiled.replace_idle(rule).lower(storage, buffer, other, busy, continuing)
        references[name] = snapshot(scheduled, coupled=not busy)
    references["companion_grid"] = companion_grid()
    return references


def snapshot(scheduled, *, coupled):
    module = scheduled._module
    walk = module.coupled_controller_program if coupled else module.controller_program
    lines, events, _ = walk(_PARAMETERS, _AMPLITUDES, segments=False)
    return {
        "windows": [[row.start, row.end, row.filled, row.result] for row in scheduled.idle_windows],
        "drives": sorted(
            [
                row["start_cycles"],
                row["duration_cycles"],
                lines[row["line"]]["role"],
                row["phase_rad"],
                row["waveform"]["params"]["amplitude"],
            ]
            for row in events
            if row["kind"] == "drive"
        ),
    }


def companion_grid():
    coarse = pulse.Controller(drive_lines=[1], cycles_per_timestep=32)
    fine = pulse.Controller(drive_lines=[0, 2, 3, 4]).with_coupling_lines(
        [CouplingLine((0, 1), cycles_per_timestep=8)]
    )
    system = pulse.systems.cat_chain(2).replace(
        control_system=pulse.ControlSystem(controllers=[coarse, fine], reference_clock_ghz=1.0)
    )
    storage, buffer, other = [system.qudits[index] for index in (0, 1, 2)]

    @pulse.kernel
    def short_pump(storage, window):
        coupling = get_coupling_line(storage, buffer)
        drive(coupling, square(window // 2, 0.5), tone=coupling.tone)

    rule = pulse.IdleReplacement(
        short_pump, threshold=16, qudits=[storage], leading=True, trailing=True
    )
    compiled = pulse.compile(host, quantum_system=system, schedule="asap").replace_idle(rule)
    return {
        name: snapshot(compiled.lower(storage, buffer, other, busy, False), coupled=not busy)
        for name, busy in (("available", False), ("busy", True))
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
