# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python's schedule summaries for fixed and variable placements."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.controller import check
from cudaq_pulse.summary import summary

from tests.test_schedule_summary import (
    LANES,
    POLICIES,
    QS,
    SMALL,
    Q,
    compiled_lines,
    nested,
    three_lines,
)


@pulse.kernel(unroll_threshold=0)
def feedback_rounds(a, b):
    ra, da, db = get_readout_line(a), get_drive_line(a), get_drive_line(b)
    for _ in range(5):
        measured = readout(ra, square(40, 0.05))
        sync(ra, da, db)
        if measured:
            drive(da, square(24, 0.1))
        else:
            drive(db, square(24, 0.1))
        sync(ra, da, db)


@pulse.kernel(unroll_threshold=0)
def short_rounds(a, trips: int):
    line = get_drive_line(a)
    for _ in range(trips):
        drive(line, square(4, 0.1))
        wait(line, 4)


@pulse.kernel(unroll_threshold=0)
def nested_pulse_lengths(a):
    line = get_drive_line(a)
    for _ in range(10**12):
        drive(line, square(4, 0.1))
        for _ in range(3):
            wait(line, 4)
            drive(line, square(16, 0.1))
        wait(line, 4)


@pulse.kernel
def probe_with_readout(a):
    line = get_readout_line(a)
    signal = probe(line, square(48, 0.05))
    acquire(signal, 8, square(16, 1.0), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))
    readout(line, square(32, 0.07))


@pulse.kernel(unroll_threshold=0)
def long_rounds(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    for _ in range(10**12):
        drive(da, square(4, 0.1))
        drive(db, square(8, 0.1))
        sync(da, db)


@pulse.kernel(unroll_threshold=0)
def long_rounds_with_waits(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    wait(da, 6)
    sync(da, db)
    for _ in range(10**12):
        drive(da, square(4, 0.1))
        drive(db, square(8, 0.1))
        sync(da, db)
    wait(db, 4)


@pulse.classical(max_latency_ns=50.0)
def schedule_delay() -> float:
    return 20.0


def variable_round(tied):
    @pulse.kernel
    def timed(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        drive(db, square(400, 0.01))
        if tied:
            sync(da, db)
        wait(da, schedule_delay.submit().result(), bounds=(8, 100))
        drive(da, square(40, 0.1))
        drive(db, square(16, 0.1))

    return timed


def fixture():
    unlimited = pulse.ControlSystem()
    rows = {
        policy: summary(
            compiled_lines(three_lines, policy, LANES if "rcp" in policy else unlimited),
            *Q,
        )
        for policy in POLICIES
    }
    rows["refused"] = summary(compiled_lines(three_lines, "asap", SMALL), *Q)
    rows["nested"] = summary(
        pulse.compile(nested, quantum_system=QS, schedule="asap"), *Q[:2], 100, 10
    )
    rows["long_rounds"] = summary(
        pulse.compile(long_rounds, quantum_system=QS, schedule="asap"), *Q[:2]
    )
    rows["long_rounds_with_waits"] = summary(
        pulse.compile(long_rounds_with_waits, quantum_system=QS, schedule="asap"), *Q[:2]
    )
    controller = pulse.Controller(detectors={Q[0].index: 4}, detector_recovery_cycles=7)
    rows["feedback_rounds"] = summary(
        pulse.compile(
            feedback_rounds, quantum_system=QS, control_system=controller, schedule="asap"
        ),
        *Q[:2],
    )
    rows["probe_with_readout"] = summary(
        pulse.compile(
            probe_with_readout, quantum_system=QS, control_system=controller, schedule="asap"
        ),
        Q[0],
    )
    controller = pulse.Controller(min_pulse_cycles=8)
    rows["short_rounds"] = summary(
        pulse.compile(short_rounds, quantum_system=QS, control_system=controller, schedule="asap"),
        Q[0],
        100,
    )
    compiled = pulse.compile(short_rounds, quantum_system=QS, schedule="asap")
    boundary = {}
    for trips in (10_000, 10_001):
        violations = check(compiled.lower(Q[0], trips), controller)
        boundary[str(trips)] = {
            "count": len(violations),
            "eager": type(violations) is list,
            "first": violations[0],
            "middle": violations[len(violations) // 2],
            "last": violations[-1],
        }
    rows["pulse_length_check"] = {
        "eager_violations": list(check(compiled.lower(Q[0], 100), controller)),
        "boundary": boundary,
    }
    mixed = pulse.compile(nested_pulse_lengths, quantum_system=QS, schedule="asap").lower(Q[0])
    violations = check(mixed, pulse.Controller(min_pulse_cycles=8, max_pulse_cycles=12))
    rows["pulse_length_check"]["nested"] = {
        "count": len(violations),
        "first": violations[0],
        "middle": violations[len(violations) // 2],
        "last": violations[-1],
    }
    for tied, label in [(False, "sliding"), (True, "tied")]:
        compiled = pulse.compile(variable_round(tied), quantum_system=QS, schedule="asap")
        rows[f"variable_{label}"] = summary(compiled, *Q[:2])
    return rows


if __name__ == "__main__":
    Path(__file__).with_name("schedule_usage.json").write_text(
        json.dumps(fixture(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
