# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import cudaq_pulse as pulse
import pytest


@pulse.kernel
def branch_host(a, b, c):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rc = get_readout_line(c)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, dc, ra, rc)
    outcome = readout(rc, square(200, 0.05))
    drive(db, square(2000, 0.01))
    sync(da, db, dc, ra, rc)
    if outcome:
        drive(da, square(40, 0.2))
    sync(da, db, dc, ra, rc)
    drive(da, square(40, 0.1))


@pulse.kernel
def branch_probe_fill(qudit, window):
    drive(get_drive_line(qudit), square(40, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
def test_plain_branch_probe_leaves_the_window_alone(schedule):
    path = Path(__file__).with_name("fixtures") / "idle_branch_probe.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    system = pulse.QuantumSystem.from_dict(fixture["system"])
    compiled = pulse.compile(branch_host, quantum_system=system, schedule=schedule)
    plain = compiled.lower(*system.qudits)
    rule = pulse.IdleReplacement(branch_probe_fill, threshold=300, qudits=[system.qudits[0]])
    placed = compiled.replace_idle(rule).lower(*system.qudits)
    assert placed.mlir() == plain.mlir()
    assert [
        [window.qudit, window.start, window.end, window.rounds, window.filled, window.result]
        for window in placed.idle_windows
    ] == [fixture["window"]]
