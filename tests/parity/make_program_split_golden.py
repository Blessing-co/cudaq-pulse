# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write the Python reference for the Rust split-shot tests to stdout."""

import json

import cudaq_pulse as pulse
from cudaq_pulse._program_pieces import programs_at
from cudaq_pulse.controller import Shot
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync, wait
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.summary import summary

TARGET = pulse.quantum_system(
    name="split",
    qudits={0: PhysicalQudit(0, 5e9, 30.0, 20.0, anharmonicity_hz=-250e6)},
    clock_ghz=2,
)
QUDIT = TARGET.qudits[0]


@pulse.kernel(unroll_threshold=0)
def rounds():
    line = get_drive_line(QUDIT)
    for _ in range(6):
        drive(line, square(8, 0.1))
        wait(line, 8)


@pulse.kernel
def flat():
    line = get_drive_line(QUDIT)
    receiver = get_readout_line(QUDIT)
    wait(line, 4)
    drive(line, square(8, 0.1))
    sync(line, receiver)
    readout(receiver, square(12, 0.2))


def controller_instruction_limits(options, shot):
    cases = (
        ("flat", flat, 4, {}),
        ("rolled", rounds, 2, {}),
        ("unrolled", rounds, 12, {"supports": ("play", "wait", "sync")}),
    )
    result = {}
    for label, kernel, count, capabilities in cases:
        settings = dict(drive_lines=[0], readout_lines=[0], shot=shot, **capabilities)
        fits = pulse.Controller(max_instructions=count, **settings)
        refused = pulse.Controller(max_instructions=count - 1, **settings)
        pulse.compile(kernel, control_system=fits, **options).lower()
        whole = pulse.compile(kernel, **options).lower()
        checked = list(pulse.controller.check(whole, limits=refused))
        try:
            pulse.compile(kernel, control_system=refused, **options).lower()
        except pulse.controller.ControllerLimitError as error:
            assert list(error.violations) == checked
            result[label] = {"violations": checked, "exceeded": list(error.exceeded)}
        else:
            raise AssertionError("the program exceeds the controller's instruction memory")
    whole = pulse.compile(rounds, **options).lower()
    split = programs_at(whole, (32, 64), float(shot.program_gap))
    # programs_at returns the windows, so check the piece-local diagnostic.
    narrow = pulse.Controller(max_instructions=3, supports=("play", "wait", "sync"))
    result["pieces"] = [list(pulse.controller.check(piece, limits=narrow)) for piece in split]
    return result


def drives(program):
    return [
        (event["start_cycles"], event["duration_cycles"])
        for event in program.export_to_controller()["events"]
        if event["kind"] == "drive"
    ]


def fixture():
    options = {"quantum_system": TARGET, "passes": ()}
    whole = pulse.compile(rounds, **options).lower()
    shot = Shot(programs_per_shot=3, program_gap=2000.0, tones_across_programs="continue")
    control = pulse.Controller(
        drive_lines=[0],
        supports=("play", "wait", "sync"),
        max_line_instructions={"drive": 4},
        shot=shot,
    )
    split = pulse.compile(rounds, control_system=control, **options).lower()
    manual = programs_at(whole, split.program_starts[1:], float(shot.program_gap))
    assert [drives(program) for program in manual] == [
        drives(program) for program in split.programs
    ]
    return {
        "controller_instruction_limits": controller_instruction_limits(options, shot),
        "checks": {
            "split": list(pulse.controller.check(split)),
            "whole": list(pulse.controller.check(whole, limits=control)),
            "split_with_stricter_memory": list(
                pulse.controller.check(split, limits=pulse.Controller(waveform_memory_samples=7))
            ),
            "split_with_looser_memory": list(
                pulse.controller.check(split, limits=pulse.Controller(waveform_memory_samples=8))
            ),
        },
        "starts": split.program_starts,
        "whole": drives(whole),
        "pieces": [drives(program) for program in split.programs],
        "summary_programs": summary(split)["programs"],
        "gap_ns": float(split.shot_duration()) - float(whole.shot_duration()),
    }


if __name__ == "__main__":
    print(json.dumps(fixture(), indent=2))
