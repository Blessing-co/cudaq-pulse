# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record checks and timing known before binding, and a retained call's duration."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._call_schedule import CallSchedule
from cudaq_pulse._loops import schedule_of
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.compiler import ScheduledEvent


@pulse.kernel
def width(q, length: float):
    line = get_drive_line(q)
    drive(line, square(length * pulse.ns, 0.2))


@pulse.kernel
def sigma(q, shape: float):
    line = get_drive_line(q)
    drive(line, gaussian(32, 0.2, shape * pulse.ns))


@pulse.kernel
def bounded(q, length: float):
    line = get_drive_line(q)
    wait(line, length * pulse.ns, bounds=(2 * pulse.ns, 4 * pulse.ns))
    drive(line, square(32, 0.2))


@pulse.kernel
def fixed(q):
    line = get_drive_line(q)
    drive(line, square(32, 0.2))


def retained_call():
    path = Path(__file__).with_name("fixtures") / "retained_call_timing.mlir"
    module = native.MLIRPipeline().parse_to_module(path.read_text(encoding="utf-8"))
    before = schedule_of(module.event_tree(10_000), ScheduledEvent)
    module.schedule("asap")
    after = schedule_of(module.event_tree(10_000), ScheduledEvent)
    assert isinstance(before, CallSchedule)
    assert isinstance(after, CallSchedule)
    return {"before": before.latest_end(), "after": after.latest_end(), "mlir": module.print()}


def fixture():
    system = pulse.quantum_system("transmon_surface17", layout=[0])
    qudit = system.qudits[0]
    cases = {}
    for kernel, values in ((width, (16.0,)), (sigma, (4.0,)), (bounded, (3.0,)), (fixed, ())):
        call = pulse.compile(kernel, quantum_system=system).lower(qudit, *values)
        source = call.generic
        assert call.waits is source.waits
        waits = source.waits
        rejected = False
        if values:
            try:
                source.bind([-1.0])
            except pulse.InvalidValueError:
                rejected = True
        cases[kernel.__name__] = {
            "call_scheduled": call.scheduled,
            "generic_scheduled": source.scheduled,
            "waits": None
            if waits is None
            else {"durations": bool(waits), "sigmas": bool(waits.sigmas)},
            "rejects_negative_binding": rejected,
        }
    return {"compiled": cases, "retained_call": retained_call()}


if __name__ == "__main__":
    Path(__file__).with_name("scheduled_metadata.json").write_text(
        json.dumps(fixture(), indent=2) + "\n", encoding="utf-8"
    )
