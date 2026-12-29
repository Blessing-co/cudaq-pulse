# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import cudaq_pulse as pulse


@pulse.kernel
def detector_round(qudit_a, qudit_b):
    line_a = get_readout_line(qudit_a)
    line_b = get_readout_line(qudit_b)
    for _ in range(100):
        readout(line_a, square(40, 0.05))
        readout(line_b, square(48, 0.05))


@pulse.kernel
def feedback_round(qudit_a, qudit_b):
    line_a = get_drive_line(qudit_a)
    line_b = get_drive_line(qudit_b)
    acquisition = get_readout_line(qudit_a)
    outcome = readout(acquisition, square(40, 0.05))
    sync(acquisition, line_a)
    for _ in range(100):
        if outcome:
            drive(line_a, square(8, 0.1))
        wait(line_a, 3)
        drive(line_b, square(5, 0.1))


def test_out_of_step_controller_checks_match_fixture():
    path = Path(__file__).with_name("fixtures") / "unsynced_controller_limits.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    system = pulse.QuantumSystem.from_dict(fixture["system"])
    for name, kernel, limits in (
        (
            "detector",
            detector_round,
            pulse.Controller(detectors={0: 0, 1: 0}, detector_recovery_cycles=30),
        ),
        ("feedback", feedback_round, pulse.Controller(feedback_latency_cycles=500)),
    ):
        placed = pulse.compile(
            kernel, quantum_system=system, schedule="asap", unroll_threshold=0, passes=()
        ).lower(*system.qudits)
        assert list(pulse.controller.check(placed, limits)) == fixture[name]
