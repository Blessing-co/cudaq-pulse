# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controller instruction counts outside the controller export's scope."""

import dataclasses
import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.controller import ControllerLimitError, DriveLine, ReadoutLine
from cudaq_pulse.ops import (
    acquire,
    drive,
    gaussian,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    probe,
    readout,
    shift_frequency,
    square,
    sync,
)
from cudaq_pulse.quantum_systems import PhysicalQudit


@pulse.classical(link="decoder", max_latency_ns=100)
def instruction_reply(measurement: pulse.Bits) -> bool:
    return bool(measurement[0])


@pulse.kernel(unroll_threshold=0)
def distributed(a, b):
    receiver = get_readout_line(a)
    output = get_drive_line(b)
    for _ in range(6):
        measured = readout(receiver, square(40, 0.05))
        if instruction_reply.submit([measured]).result():
            drive(output, square(24, 0.1))
        sync(receiver, output)


@pulse.kernel
def probed(a):
    receiver = get_readout_line(a)
    signal = probe(receiver, square(48, 0.05))
    acquire(signal, 8, square(16, 1.0), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))
    readout(receiver, square(32, 0.07))


@pulse.kernel
def coupled(a, b):
    drive(get_coupling_line(a), square(40, 0.05))
    drive(get_coupling_line(b, a), square(40, -0.025))


@pulse.kernel
def nested_readouts(a, b, c):
    first = readout(get_readout_line(a), square(40, 0.05))
    second = readout(get_readout_line(b), square(40, 0.05))
    output = get_drive_line(c)
    if first:
        if second:
            drive(output, square(24, 0.1))
    if second:
        drive(output, square(16, 0.05))


def system(control, count=2):
    return pulse.quantum_system(
        name="instruction_placement",
        clock_ghz=2.0,
        qudits={
            index: PhysicalQudit(index, 5e9 + index * 1e8, 0.0, 0.0, anharmonicity_hz=-3e8)
            for index in range(count)
        },
        control_system=control,
    )


def record(kernel, described, counts):
    machine = described.control_system

    def placed(less):
        controllers = [
            dataclasses.replace(controller, max_instructions=count - less)
            for controller, count in zip(machine.controllers, counts, strict=True)
        ]
        control = dataclasses.replace(machine, controllers=controllers)
        return pulse.compile(
            kernel, quantum_system=described, control_system=control, schedule="asap", passes=()
        ).lower(*described.qudits)

    placed(0)
    try:
        placed(1)
    except ControllerLimitError as error:
        data = described.as_dict()
        data.pop("written_by", None)
        case = {
            "system": data,
            "counts": counts,
            "violations": list(error.violations),
            "exceeded": list(error.exceeded),
        }
        if len(counts) > 1:
            case["display"] = str(error)
        return case
    raise AssertionError("expected an instruction limit failure")


def condition_readouts():
    control = pulse.ControlSystem(
        controllers=[pulse.Controller(readout_lines=[0, 1], drive_lines=[2])]
    )
    target = system(control, count=3)
    placed = pulse.compile(
        nested_readouts, quantum_system=target, schedule="asap", passes=()
    ).lower(*target.qudits)
    fits = pulse.Controller(max_condition_readouts=2)
    limited = pulse.Controller(max_condition_readouts=1)
    assert not pulse.controller.check(placed, limits=fits)
    data = target.as_dict()
    data.pop("written_by", None)
    return {
        "system": data,
        "violations": list(pulse.controller.check(placed, limits=limited)),
        "routing": feedback_routes(placed),
    }


def feedback_routes(placed):
    routes = {}
    for name, sources, readouts in (
        ("named", ["feed"], [ReadoutLine(0, name="feed"), ReadoutLine(1, name="deny")]),
        ("shared", [0], [ReadoutLine([0, 1], name="feed", max_concurrent_tones=2)]),
        ("none", [], [0, 1]),
    ):
        controller = pulse.Controller(
            drive_lines=[DriveLine(2, feedback_from=sources)], readout_lines=readouts
        )
        control = pulse.ControlSystem(controllers=[controller])
        routes[name] = {
            "controller": system(control, count=3).as_dict()["control_system"]["controllers"][0],
            "violations": list(pulse.controller.check(placed, limits=controller)),
        }
    return routes


@pulse.kernel(unroll_threshold=0)
def shared_instructions(a, b):
    first, second = get_drive_line(a), get_drive_line(b)
    for _ in range(3):
        drive(first, square(24, 0.1))
        sync(first, second)
        drive(second, square(24, 0.1))
        sync(first, second)


def line_instruction_overrides():
    target = system(pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=[0, 1])]))
    placed = pulse.compile(
        shared_instructions, quantum_system=target, schedule="asap", passes=()
    ).lower(*target.qudits)
    cases = {}
    for name, controller in (
        (
            "own_capacity",
            pulse.Controller(
                drive_lines=[DriveLine([0, 1], max_instructions=17)],
                supports=("play", "wait", "sync"),
                max_line_instructions={"drive": 24},
            ),
        ),
        (
            "role_capacity",
            pulse.Controller(drive_lines=[DriveLine([0, 1])], max_line_instructions={"drive": 5}),
        ),
    ):
        control = pulse.ControlSystem(controllers=[controller])
        cases[name] = {
            "controller": system(control).as_dict()["control_system"]["controllers"][0],
            "violations": list(pulse.controller.check(placed, limits=controller)),
        }
    data = target.as_dict()
    data.pop("written_by", None)
    memory = {}
    for runs_loops, count in ((True, 2), (False, 6)):
        settings = {} if runs_loops else {"supports": ("play", "wait", "sync")}
        limit = pulse.Controller(max_pulses=count - 1, **settings)
        fits = pulse.Controller(max_pulses=count, **settings)
        assert not pulse.controller.check(placed, limits=fits)
        memory["rolled" if runs_loops else "expanded"] = {
            "max_pulses": count - 1,
            "runs_loops": runs_loops,
            "violations": list(pulse.controller.check(placed, limits=limit)),
        }
    return {"system": data, "cases": cases, "pulse_memory": memory}


@pulse.kernel
def analog_drives(a, b):
    first, second = get_drive_line(a), get_drive_line(b)
    shift_frequency(first.tone, 5e8)
    shift_frequency(second.tone, 5e8)
    drive(first, square(40, 0.1))
    drive(second, square(40, 0.1))


def drive_analog_overrides():
    target = system(pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=[0, 1])]))
    placed = pulse.compile(analog_drives, quantum_system=target, schedule="asap", passes=()).lower(
        *target.qudits
    )
    limits = pulse.Controller(
        sample_rate_ghz=1.0,
        drive_lines=[DriveLine(0, max_slew_per_ns=float("inf"), max_frequency_offset_hz=4e8), 1],
        max_slew_per_ns=0.05,
        max_frequency_offset_hz=6e8,
    )
    data = target.as_dict()
    data.pop("written_by", None)
    return {
        "system": data,
        "controller": system(pulse.ControlSystem(controllers=[limits])).as_dict()["control_system"][
            "controllers"
        ][0],
        "violations": list(pulse.controller.check(placed, limits=limits)),
    }


@pulse.kernel
def shared_capacity(a, b, c):
    first, second, third = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    drive(first, square(32, 0.125))
    sync(first, second, third)
    drive(second, square(32, 0.25))
    sync(first, second, third)
    drive(third, gaussian(40, 0.125, 8))


def shared_output_capacity():
    control = pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=[0, 1, 2])])
    target = system(control, count=3)
    placed = pulse.compile(
        shared_capacity, quantum_system=target, schedule="asap", passes=()
    ).lower(*target.qudits)
    settings = {"drive_lines": [DriveLine([0, 1, 2])], "sample_rate_ghz": 1.0}
    limited = pulse.Controller(waveform_memory_samples=35, max_frequencies_per_line=2, **settings)
    fits = pulse.Controller(waveform_memory_samples=36, max_frequencies_per_line=3, **settings)
    assert not pulse.controller.check(placed, limits=fits)
    data = target.as_dict()
    data.pop("written_by", None)
    cases = {}
    for name, controller in (("limited", limited), ("fits", fits)):
        control = pulse.ControlSystem(controllers=[controller])
        cases[name] = {
            "controller": system(control, count=3).as_dict()["control_system"]["controllers"][0],
            "violations": list(pulse.controller.check(placed, limits=controller)),
        }
    return {"system": data, "cases": cases}


@pulse.kernel
def feedline_tones(a, b, c, d, sequential):
    first, second = get_readout_line(a), get_readout_line(b)
    third, fourth = get_readout_line(c), get_readout_line(d)
    readout(first, square(40, 0.05))
    if sequential:
        sync(first, second, third, fourth)
    signal = probe(second, square(40, 0.05))
    acquire(signal, 8, square(16, 1.0), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))
    if sequential:
        sync(first, second, third, fourth)
    readout(third, square(40, 0.05))
    if sequential:
        sync(first, second, third, fourth)
    readout(fourth, square(40, 0.05))


def shared_output_active_tones():
    qudits = [0, 1, 2, 3]
    target = system(
        pulse.ControlSystem(controllers=[pulse.Controller(readout_lines=qudits)]), count=4
    )
    compiled = pulse.compile(feedline_tones, quantum_system=target, schedule="asap", passes=())
    data = target.as_dict()
    data.pop("written_by", None)
    cases = {}
    for name, sequential, tones in (
        ("overlap", False, 2),
        ("enough_tones", False, 4),
        ("touching_intervals", True, 1),
    ):
        placed = compiled.lower(*target.qudits, sequential)
        limit = pulse.Controller(
            model="feedline",
            readout_lines=[ReadoutLine(qudits, max_concurrent_tones=tones)],
        )
        configured = system(pulse.ControlSystem(controllers=[limit]), count=4)
        try:
            checked = pulse.compile(
                feedline_tones, quantum_system=configured, schedule="asap", passes=()
            ).lower(*configured.qudits, sequential)
        except ControllerLimitError as error:
            configured_check = {"display": str(error), "violations": list(error.violations)}
        else:
            configured_check = {
                "display": None,
                "violations": list(pulse.controller.check(checked)),
            }
        cases[name] = {
            "controller": configured.as_dict()["control_system"]["controllers"][0],
            "sequential": sequential,
            "violations": list(pulse.controller.check(placed, limits=limit)),
            "configured": configured_check,
        }
    return {"system": data, "cases": cases}


def fixture():
    slow = [
        capability for capability in pulse.Capability if capability is not pulse.Capability.LOOP
    ]
    first = pulse.Controller(
        model="reader", clock_ghz=2.0, readout_lines=[0], feedback_latency_cycles=20
    )
    second = pulse.Controller(model="driver", clock_ghz=1.0, drive_lines=[1], supports=slow)
    mixed = pulse.ControlSystem(
        controllers=[first, second],
        reference_clock_ghz=1.0,
        links={"decoder": pulse.Link(feedback_ns=10.0)},
    )
    probe_box = pulse.ControlSystem(controllers=[pulse.Controller(readout_lines=[0])])
    path = Path(__file__).with_name("coupling_line_configuration.json")
    coupling_box = pulse.QuantumSystem.from_dict(
        json.loads(path.read_text(encoding="utf-8"))["cases"]["declared"]["system"]
    )
    return {
        "mixed": record(distributed, system(mixed), (3, 18)),
        "probe": record(probed, system(probe_box, 1), (2,)),
        "coupling": record(coupled, coupling_box, (2,)),
        "condition_readouts": condition_readouts(),
        "line_instruction_overrides": line_instruction_overrides(),
        "drive_analog_overrides": drive_analog_overrides(),
        "shared_output_capacity": shared_output_capacity(),
        "shared_output_active_tones": shared_output_active_tones(),
    }


if __name__ == "__main__":
    print(json.dumps(fixture(), indent=2))
