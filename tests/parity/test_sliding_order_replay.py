# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import _slides
from cudaq_pulse.summary import summary


@pulse.classical(max_latency_ns=50)
def next_tau(tau: float) -> float:
    return 2.0 * tau


def test_ordered_replay_limits(monkeypatch):
    fixtures = Path(__file__).with_name("fixtures")
    timed = (fixtures / "sliding_order_timed.mlir").read_text(encoding="utf-8")
    data = json.loads((fixtures / "sliding_order_system.json").read_text(encoding="utf-8"))
    original = _slides.rolled
    declines = []

    def record(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except _slides.OrderError as refused:
            declines.append(str(refused))
            raise

    monkeypatch.setattr(_slides, "rolled", record)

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
        pulse.controller.ControllerLimitError, match="3 drives can play at once from cycle 313"
    ):
        load(2)
    assert "a pulse before one of an earlier segment" in declines

    accepted = load(3)
    assert not pulse.controller.check(accepted)
    report = summary(accepted)
    assert not report["exact"]
    assert report["lanes"]["drive"]["peak"] is None
