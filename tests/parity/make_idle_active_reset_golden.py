# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record active-reset idle window decisions, schedules, and branch probabilities."""

import json
import math
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._idle_fills import LeftAloneError
from cudaq_pulse._idle_reads import NotPlainError
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.quantum_systems import MicrowaveDrive, OscillatorModel, PhysicalQudit

SCALE = math.pi / 4.0


@pulse.kernel
def host(a, b, span: int, sync_readout_inside: bool):
    da, db, ra = get_drive_line(a), get_drive_line(b), get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    if sync_readout_inside:
        first = span // 2
        drive(db, square(first, 0.01))
        sync(db, ra)
        drive(db, square(span - first, 0.01))
    else:
        drive(db, square(span, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.05))
    sync(da, ra)
    return readout(ra, square(200, 0.05))


@pulse.kernel
def active_reset(a, _window):
    d, r = get_drive_line(a), get_readout_line(a)
    sync(d, r)
    outcome = readout(r, square(200, 0.05))
    sync(d, r)
    if outcome:
        drive(d, square(40, 0.2))


@pulse.kernel
def read_only(a, _window):
    d, r = get_drive_line(a), get_readout_line(a)
    sync(d, r)
    readout(r, square(200, 0.05))
    sync(d, r)


@pulse.kernel
def reset_host_authored_fetch(a, b, early: bool, late: bool):
    d, busy = get_drive_line(a), get_drive_line(b)
    if early:
        _unused = get_readout_line(a)
    drive(d, square(40, 0.1))
    drive(busy, square(40, 0.1))
    sync(d, busy)
    drive(busy, square(2000, 0.01))
    sync(d, busy)
    drive(d, square(40, 0.05))
    if late:
        probe = get_readout_line(a)
        sync(d, probe)
        readout(probe, square(200, 0.05))


def lower_with_idle_diagnostic(replacing, diagnostic, *values):
    """Lower a replacement and capture the diagnostic it catches internally."""
    caught = None

    def trace(_frame, event, arg):
        nonlocal caught
        if event == "exception" and arg[0] is diagnostic:
            caught = arg[1]
        return trace

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        program = replacing.lower(*values)
    finally:
        sys.settrace(previous)
    assert caught is not None, f"idle lowering must exercise {diagnostic.__name__}"
    return program, caught


def _window(window, diagnostic=None):
    result = {
        "qudit": window.qudit,
        "start_cycles": window.start,
        "end_cycles": window.end,
        "filled": window.filled,
        "result": window.result,
    }
    if diagnostic is not None:
        result["diagnostic"] = type(diagnostic).__name__
    return result


def _left_alone_window(compiled, replacing, qudits, span, *, sync_readout_inside):
    program, diagnostic = lower_with_idle_diagnostic(
        replacing, LeftAloneError, *qudits, span, sync_readout_inside
    )
    (window,) = program.idle_windows
    assert diagnostic.windows == {(window.qudit, window.start, window.end): window.result}
    plain = compiled.lower(*qudits, span, sync_readout_inside)
    assert list(program.schedule) == list(plain.schedule)
    return _window(window, diagnostic)


def _authored_readout_cases(system, rule):
    compiled = pulse.compile(reset_host_authored_fetch, quantum_system=system, schedule="asap")
    replacing = compiled.replace_idle(rule)
    errors = {}
    for late, case in ((False, "absent"), (True, "late")):
        try:
            replacing.lower(*system.qudits, False, late)
        except pulse.CompilationError as error:
            errors[case] = {"code": error.code.value, "message": str(error)}
        else:
            raise AssertionError(f"the {case} readout fetch should be refused")
    plain = compiled.lower(*system.qudits, True, False)
    checked = replacing.lower(*system.qudits, True, False)
    (window,) = checked.idle_windows
    assert not window.filled
    assert list(checked.schedule) == list(plain.schedule)
    return {"errors": errors, "unused": _window(window)}


def _readout_only_case(compiled, system):
    rule = pulse.IdleReplacement(read_only, threshold=100, align="start", qudits=[system.qudits[0]])
    plain = compiled.lower(*system.qudits, 2000, False)
    program = compiled.replace_idle(rule).lower(*system.qudits, 2000, False)
    (window,) = program.idle_windows
    assert window.filled
    assert program.duration == plain.duration
    assert [event for event in program.schedule if event.kind == "drive"] == [
        event for event in plain.schedule if event.kind == "drive"
    ]
    return {
        "window": _window(window),
        "readouts": [
            (event.qudit, event.start, event.end)
            for event in program.schedule
            if event.kind == "readout"
        ],
    }


def _controller_budget_case(system):
    # The authored program plays five pulses. The idle fill fits the available
    # cycles and the controller by itself, but exceeds the shared pulse budget.
    limited = system.replace(
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    clock_ghz=2.0,
                    max_pulses=5,
                    drive_lines=[DriveLine(index) for index in range(2)],
                    readout_lines=[ReadoutLine(index) for index in range(2)],
                ),
            ],
        ),
    )
    rule = pulse.IdleReplacement(
        active_reset, threshold=100, align="start", qudits=[limited.qudits[0]]
    )
    compiled = pulse.compile(host, quantum_system=limited, schedule="asap")
    plain = compiled.lower(*limited.qudits, 2000, False)
    checked, refused = lower_with_idle_diagnostic(
        compiled.replace_idle(rule), LeftAloneError, *limited.qudits, 2000, False
    )
    (window,) = checked.idle_windows
    assert not window.filled
    assert list(checked.schedule) == list(plain.schedule)
    assert refused.windows == {(window.qudit, window.start, window.end): window.result}
    assert window.result == (
        "left alone: with active_reset() at the window's start, where its length is read, "
        "the program does not fit the control system"
    )
    data = limited.as_dict()
    data.pop("written_by", None)
    return {"system": data, "window": _window(window)}


def fixture():
    system = pulse.quantum_system(
        name="idle reset reference",
        qudits={
            index: PhysicalQudit(
                index,
                5e9 + index * 1e8,
                0.0,
                0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=SCALE),
            )
            for index in range(2)
        },
        clock_ghz=2.0,
        model=OscillatorModel(levels={0: 2, 1: 2}),
    )
    compiled = pulse.compile(host, quantum_system=system, schedule="asap")
    rule = pulse.IdleReplacement(
        active_reset, threshold=100, align="start", qudits=[system.qudits[0]]
    )
    replacing = compiled.replace_idle(rule)
    program, reading = lower_with_idle_diagnostic(
        replacing, NotPlainError, *system.qudits, 2000, False
    )
    (filled_window,) = program.idle_windows
    result = pulse.simulate(program, dt_ns=0.25)
    return {
        "filled_window": _window(filled_window, reading),
        "short_window": _left_alone_window(
            compiled, replacing, system.qudits, 120, sync_readout_inside=False
        ),
        "busy_readout_window": _left_alone_window(
            compiled, replacing, system.qudits, 2000, sync_readout_inside=True
        ),
        "authored_readout": _authored_readout_cases(system, rule),
        "controller_budget": _controller_budget_case(system),
        "readout_only": _readout_only_case(compiled, system),
        "pulses": sorted(
            (e.kind, e.qudit, e.start, e.end)
            for e in program.schedule
            if e.kind in ("drive", "readout")
        ),
        "branches": sorted((list(b.levels), b.probability) for b in result.branches),
    }


def main():
    Path(__file__).with_name("idle_active_reset.json").write_text(
        json.dumps(fixture(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
