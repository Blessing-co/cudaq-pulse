# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare tracer fallback behavior with the Rust kernel corpus."""

import json
from itertools import product
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync, wait

FIXTURE = Path(__file__).parent / "fixtures/kernel_tracer_diagnostics.json"
EXPECTED = json.loads(FIXTURE.read_bytes())


@pulse.kernel
def one_arm_amplitude(q):
    output = get_drive_line(q)
    measured = readout(get_readout_line(q), square(40, 0.05))
    if measured:
        amplitude = 0.3
    drive(output, square(40, amplitude))


def test_measured_arm_local_is_unassigned_after_the_join():
    target = pulse.quantum_system("transmon_surface17")
    with pytest.raises(
        pulse.CompilationError, match="amplitude.*assigned in only one arm"
    ) as caught:
        pulse.compile(one_arm_amplitude, quantum_system=target).lower(target.qudits[0])
    assert caught.value.code == "unassigned_name"


@pulse.kernel
def crossed_line_slots(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    slots = [d0, d1]
    for _ in range(3):
        drive(slots[0], square(20, 0.125))
        wait(slots[0], 12)
        sync(d0, d1)
        slots[0] = slots[1]
    drive(slots[0], square(28, 0.25))


def test_crossed_line_slots_preserve_the_physical_channel_each_round():
    target = pulse.quantum_system("transmon_surface17")
    for threshold in (0, 10**6):
        observed = pulse.compile(
            crossed_line_slots, quantum_system=target, schedule="asap", unroll_threshold=threshold
        ).lower(*target.qudits[:2])
        drives = sorted(
            [event["qudit"], event["duration_cycles"]]
            for event in observed.export_to_controller()["events"]
            if event["kind"] == "drive"
        )
        assert drives == EXPECTED["crossed_line_slots"]


@pulse.kernel
def settled_rebound_aliases(r, d0, d1, d2, d3):
    r = get_readout_line(r)
    d0, d1, d2, d3 = [get_drive_line(q) for q in (d0, d1, d2, d3)]
    m0 = readout(r, square(40, 0.05))
    m1 = readout(r, square(40, 0.05))
    m2 = readout(r, square(40, 0.05))
    a = m1
    if m2:
        if m2:
            drive(d0, square(40, 0.125))
        else:
            m1 = m0
    for _ in range(2):
        if a:
            drive(d1, square(40, 0.125))
            wait(d1, 12)
        m1 = m0
        a = m2
    if a:
        drive(d2, square(40, 0.125))
    if m1:
        drive(d3, square(40, 0.125))


def test_settled_rebound_aliases_keep_independent_values():
    target = pulse.quantum_system("transmon_surface17")
    for threshold in (0, 10**6):
        observed = pulse.compile(
            settled_rebound_aliases, quantum_system=target, unroll_threshold=threshold
        ).lower(target.qudits[4], *target.qudits[:4])
        events = observed.export_to_controller()["events"]
        readouts = [event["index"] for event in events if event["kind"] == "readout"]
        assert len(readouts) == 3
        drives = [event for event in events if event["kind"] == "drive"]
        assert all(len(c["readouts"]) == 1 for event in drives for c in event["conditions"])
        for bits, expected in zip(
            product((False, True), repeat=3), EXPECTED["settled_rebound_aliases"], strict=True
        ):
            measured = dict(zip(readouts, bits, strict=True))
            carriers = sorted(
                event["qudit"]
                for event in drives
                if all(
                    measured[condition["readouts"][0]] == condition["arm"]
                    for condition in event["conditions"]
                )
            )
            assert carriers == expected
