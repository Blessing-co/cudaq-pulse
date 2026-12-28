# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import _concurrency, _slides
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.summary import summary


@pulse.classical(max_latency_ns=50)
def next_tau(tau: float) -> float:
    return 2.0 * tau


def test_ordered_replay_limits(monkeypatch):
    _check_ordered_replay(monkeypatch, 196, 313, "a pulse before one of an earlier segment")


def test_a_trip_spanning_too_many_periods_replays_exactly(monkeypatch):
    _check_ordered_replay(monkeypatch, 8000, 8000, "a trip's pulses span too many periods")


def _check_ordered_replay(monkeypatch, second_drive_start, first_violation, decline):
    fixtures = Path(__file__).with_name("fixtures")
    timed = (fixtures / "sliding_order_timed.mlir").read_text(encoding="utf-8")
    timed = timed.replace("start_cycles = 196 : i64", f"start_cycles = {second_drive_start} : i64")
    data = json.loads((fixtures / "sliding_order_system.json").read_text(encoding="utf-8"))
    original = _slides.rolled
    original_walk = pulse.controller._walk
    declines = []
    full_walks = 0

    def record(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except _slides.OrderError as refused:
            declines.append(str(refused))
            raise

    def record_walk(*args, **kwargs):
        nonlocal full_walks
        if kwargs.get("summary") is None:
            full_walks += 1
        return original_walk(*args, **kwargs)

    monkeypatch.setattr(_slides, "rolled", record)
    monkeypatch.setattr(pulse.controller, "_walk", record_walk)

    def load(limit):
        data["control_system"]["max_concurrent_drives"] = limit
        system = pulse.QuantumSystem.from_dict(data)
        return pulse.load(
            timed,
            entry="main",
            qudits=list(system.qudits),
            classical=[next_tau],
            values={"tau0": 10.0},
            links={0: "controller"},
        )

    with pytest.raises(
        pulse.controller.ControllerLimitError,
        match=f"3 drives can play at once from cycle {first_violation}:",
    ) as refused:
        load(2)
    assert declines == [decline]
    assert full_walks == 1
    assert "97 more such waits" in str(refused.value)

    accepted = load(3)
    assert not pulse.controller.check(accepted)
    report = summary(accepted)
    assert not report["exact"]
    assert report["lanes"]["drive"]["peak"] is None


@pulse.kernel
def sliding_pair(a, b, tau0: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    wait(da, next_tau.submit(tau0).result(), bounds=(16, 4000))
    drive(da, square(40, 0.1))
    wait(db, 600)
    drive(db, square(40, 0.1))


@pulse.kernel
def synchronized_pair(a, b, tau0: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    wait(da, next_tau.submit(tau0).result(), bounds=(16, 4000))
    sync(da, db)
    drive(da, square(40, 0.1))
    sync(da, db)
    drive(db, square(40, 0.1))


def test_bounded_sliding_for_a_shared_drive_line():
    fixtures = Path(__file__).with_name("fixtures")
    data = json.loads((fixtures / "sliding_order_system.json").read_text(encoding="utf-8"))
    control = data["control_system"]
    control["max_concurrent_drives"] = None

    def lower(kernel=sliding_pair):
        system = pulse.QuantumSystem.from_dict(data)
        return pulse.compile(kernel, quantum_system=system, schedule="asap").lower(
            system.qudits[0], system.qudits[1], 10.0
        )

    program = lower()
    explicit = pulse.Controller(drive_lines=[DriveLine([0, 1], max_concurrent_tones=1), 2])
    [violation] = pulse.controller.check(program, explicit)
    assert "can play 2 tones at once from cycle 600" in violation
    assert "the wait on d0 that ends at cycle 117 (up to 3984 cycles later)" in violation

    control["controllers"][0]["drive_lines"] = [
        {"qudits": [0, 1], "max_concurrent_tones": 1},
        2,
    ]
    with pytest.raises(pulse.controller.ControllerLimitError) as refused:
        lower()
    assert violation in str(refused.value)
    assert not pulse.controller.check(lower(synchronized_pair))

    control["controllers"][0]["drive_lines"][0]["max_concurrent_tones"] = 2
    assert not pulse.controller.check(lower())


def test_non_nested_branch_paths_in_one_sliding_segment():
    windows = [
        (0, 20, {"conditions": [(1, True), (7, True)]}),
        (10, 30, {"conditions": [(2, True), (7, False)]}),
        (15, 25, {"conditions": [(9, True)]}),
    ]

    def together(active):
        return _concurrency._together(
            [
                ({(branch, ()): arm for branch, arm in event["conditions"]}, 1)
                for _, _, event in active
            ]
        )

    assert _slides.own(windows, together) == [(0, 1), (15, 2), (25, 1), (30, 0)]
