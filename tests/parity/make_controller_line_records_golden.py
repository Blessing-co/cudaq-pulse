# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture system-file records for Python's physical controller lines."""

import json
import math
from pathlib import Path

from cudaq_pulse import (
    CompilationError,
    Controller,
    ControlSystem,
    InvalidValueError,
    QuantumSystem,
    QuantumSystemDefinitionError,
    UnsupportedError,
    compile,
    kernel,
    ns,
)
from cudaq_pulse._named_lines import LineKeywordError
from cudaq_pulse._target import export as export_target
from cudaq_pulse.controller import DriveLine, MoveLine, ReadoutLine
from cudaq_pulse.kernel._emitter import _bind_positional
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_move_line,
    get_readout_line,
    move,
    readout,
    square,
)
from cudaq_pulse.quantum_systems.base import DragPulse, VirtualZ


def configuration_fixture():
    controller = Controller(
        clock_ghz=2.0,
        drive_lines=[
            DriveLine(0),
            DriveLine(
                1,
                delay_ns=4 * ns,
                name="ef",
                transition=(1, 2),
                amplitude_scale_rad_per_ns=0.15,
                max_slew_per_ns=math.inf,
                max_frequency_offset_hz=0.0,
                max_instructions=12,
                reaches_moving=True,
                feedback_from=["feed", 1, "feed"],
                calibrations={
                    "x90": DragPulse(duration_ns=40.0, sigma_ns=10.0, amplitude=0.2),
                    "z": VirtualZ(phase_rad=math.pi),
                },
            ),
            DriveLine([2, 3], max_concurrent_tones=2),
            DriveLine([4, 5], broadcast=True, frequency_hz=5.1e9, name="lab's global"),
        ],
        readout_lines=[
            ReadoutLine(1, return_delay_ns=9 * ns),
            ReadoutLine(
                [3, 2],
                delay_ns=2.5 * ns,
                name="feed",
                max_concurrent_tones=2,
                max_instructions=16,
                transition=(0, 2),
                return_delay_ns={2: 15 * ns},
            ),
            ReadoutLine([4, 5], return_delay_ns={4: 8 * ns, 5: 8 * ns}),
        ],
    )
    data = controller.as_dict()
    records = {key: data[key] for key in ("drive_lines", "readout_lines")}
    records["display"] = {
        "drive_lines": [repr(line) for line in controller.drive_lines],
        "readout_lines": [repr(line) for line in controller.readout_lines],
    }
    records["readout_role"] = readout_role_cases()
    records["missing_names"] = missing_name_cases()
    records["unnamed_binding"] = unnamed_binding_cases()
    records["authored_move_lines"] = authored_move_lines()
    return records


def authored_move_lines():
    class Tweezers(MoveLine):
        def shortest_ns(self, positions, at, moving):
            return 13.25 if at[0] == 0 else 1.5

    source = json.loads(
        (Path(__file__).with_name("systems") / "neutral-atom.json").read_text(encoding="utf-8")
    )
    extra_site = [20.0, 0.0]
    source["sites"].append(extra_site)
    controllers = [
        {"clock_ghz": 1.0, "drive_lines": [0, 1], "readout_lines": [0, 1]},
        {"clock_ghz": 1.0, "drive_lines": [2, 3], "readout_lines": [2, 3]},
    ]
    lines = [[Tweezers(name="park")], [Tweezers(), Tweezers(name="tweezers")]]
    control = ControlSystem(
        controllers=[
            Controller(**settings, move_lines=moves)
            for settings, moves in zip(controllers, lines, strict=True)
        ]
    )
    system = QuantumSystem.from_dict(source).replace(control_system=control)

    @kernel
    def round_trip(atom):
        line = get_move_line(line="tweezers")
        move(line, atom, to=4)
        move(line, atom, to=0)

    program = compile(round_trip, quantum_system=system, schedule="asap").lower(system.qudits[0])
    _, sites = program._module.site_tree()
    source["control_system"] = {
        "controllers": [controllers[0], {**controllers[1], "move_lines": [{"name": "tweezers"}]}]
    }
    try:
        QuantumSystem.from_dict(source)
    except QuantumSystemDefinitionError as error:
        file_rejection = error.problems[0].path
    else:
        raise AssertionError("expected a file to reject executable move lines")
    return {
        "controllers": controllers,
        "extra_site": extra_site,
        "target_rows": export_target(system)["move_lines"],
        "moves": [[site[4], site[5]] for site in sites if site[0] == "move"],
        "file_rejection": file_rejection,
    }


def unnamed_binding_cases():
    cases = {}
    for role, operation in (("drive", get_drive_line), ("readout", get_readout_line)):
        try:
            _bind_positional(operation, [None], {"line": "absent"})
        except LineKeywordError as error:
            cases[role] = {"kind": type(error).__name__, "code": error.code}
        else:
            raise AssertionError("the unnamed line binder accepted line=")
    return cases


def readout_role_cases():
    source = json.loads(
        (Path(__file__).with_name("systems") / "oscillator.system.json").read_text(encoding="utf-8")
    )
    restricted = {
        "broadcast": True,
        "frequency_hz": 5.1e9,
        "amplitude_scale_rad_per_ns": 0.15,
        "max_slew_per_ns": 0.3,
        "max_frequency_offset_hz": 2e7,
        "feedback_from": ["feed"],
        "reaches_moving": True,
    }
    base = {"qudits": [1, 0], "name": "feed", "max_concurrent_tones": 2}
    valid = ReadoutLine(**base)
    properties = {key: getattr(valid, key) for key in restricted}
    explicit = {
        **base,
        **{key: value for key, value in properties.items() if key != "amplitude_scale_rad_per_ns"},
    }

    def system_with(record):
        control = {"controllers": [{"readout_lines": [record]}]}
        return QuantumSystem.from_dict({**source, "control_system": control})

    controller = system_with(explicit).control_system.controllers[0]
    (record,) = controller.as_dict()["readout_lines"]
    assert record == base
    assert {key: getattr(controller.readout_lines[0], key) for key in restricted} == properties
    rejected = []
    for key, value in restricted.items():
        invalid = {**base, key: value}
        try:
            ReadoutLine(**invalid)
        except (InvalidValueError, UnsupportedError):
            pass
        else:
            raise AssertionError(f"ReadoutLine accepted {key}")
        try:
            system_with(invalid)
        except (QuantumSystemDefinitionError, UnsupportedError):
            rejected.append({key: value})
        else:
            raise AssertionError(f"The system reader accepted readout {key}")
    return {"explicit": explicit, "record": record, "properties": properties, "rejected": rejected}


def missing_name_cases():
    source = json.loads(
        (Path(__file__).with_name("systems") / "oscillator.system.json").read_text(encoding="utf-8")
    )
    plain = {"controllers": [{"drive_lines": [0, 1], "readout_lines": [0, 1]}]}
    named = {
        "controllers": [
            {
                "drive_lines": [{"qudit": 0, "name": "main"}, {"qudit": 1, "name": "other"}],
                "readout_lines": [0, {"qudit": 1, "name": "feed"}],
            }
        ]
    }
    return [
        missing_name_case(source, plain, 0, "drive", "absent"),
        missing_name_case(source, plain, 1, "readout", "absent"),
        missing_name_case(source, named, 0, "drive", "clock's pulse"),
        missing_name_case(source, named, 0, "readout", "missing"),
    ]


def missing_name_case(source, control, carrier, role, name):
    @kernel
    def missing_drive(qudit):
        drive(get_drive_line(qudit, line=name), square(40, 0.05))

    @kernel
    def missing_readout(qudit):
        readout(get_readout_line(qudit, line=name), square(40, 0.05))

    system = QuantumSystem.from_dict({**source, "control_system": control})
    failed = missing_drive if role == "drive" else missing_readout
    try:
        compile(failed, quantum_system=system).lower(system.qudits[carrier])
    except CompilationError as error:
        return {
            "control": control,
            "carrier": carrier,
            "role": role,
            "name": name,
            "kind": type(error).__name__,
            "code": error.code,
            "message": str(error),
        }
    raise AssertionError("expected a missing named line")


def main():
    Path(__file__).with_name("controller_line_records.json").write_text(
        json.dumps(configuration_fixture(), indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
