# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared-line tone occupancy fixtures consumed by Rust controller checks."""

import json
from pathlib import Path
from types import SimpleNamespace

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._shared_lines import _AtOnce, _TangledError
from cudaq_pulse.controller import ControllerLimitError, ReadoutLine
from cudaq_pulse.ops import get_readout_line, readout, square, wait
from cudaq_pulse.quantum_systems import PhysicalQudit

EXPECTED = json.loads((Path(__file__).parent / "fixtures/shared_line_branches.json").read_bytes())


def test_non_nested_branches_preserve_python_fallback_counts_and_witnesses():
    for case in EXPECTED["paths"]:
        playing = []
        for index, path in enumerate(case["paths"]):
            event = {
                "index": index,
                "conditions": [{"branch": branch, "arm": arm} for branch, arm in path],
            }
            playing.append((0, 10, event, ()))
        line = SimpleNamespace(tones=case["tones"])
        with pytest.raises(_TangledError):
            _AtOnce(line)._sweep(playing, True, None)
        count = _AtOnce(line)
        count.sweep(playing)
        assert count.count == case["count"]
        assert [event["index"] for event in count.playing] == case["playing"]


@pulse.kernel
def measured_feedline(a, b, c, condition):
    first = get_readout_line(a)
    second = get_readout_line(b)
    third = get_readout_line(c)
    trigger = get_readout_line(condition)
    m = readout(trigger, square(40, 0.05))
    n = readout(trigger, square(40, 0.05))
    if m:
        readout(first, square(400, 0.05))
    else:
        if n:
            readout(second, square(400, 0.05))
    wait(third, 200)
    readout(third, square(40, 0.05))


def test_fixed_nested_branches_are_checked_for_explicit_and_configured_feedlines():
    def system(controller):
        return pulse.quantum_system(
            name="instruction_placement",
            clock_ghz=2.0,
            qudits={
                index: PhysicalQudit(index, 5e9 + index * 1e8, 0.0, 0.0, anharmonicity_hz=-3e8)
                for index in range(4)
            },
            control_system=pulse.ControlSystem(controllers=[controller]),
        )

    def place(target):
        return pulse.compile(
            measured_feedline, quantum_system=target, schedule="asap", passes=()
        ).lower(*target.qudits)

    placed = place(system(pulse.Controller(readout_lines=[0, 1, 2, 3])))
    for tones, expected in EXPECTED["checked"].items():
        controller = pulse.Controller(
            model="feedline",
            readout_lines=[ReadoutLine([0, 1, 2], max_concurrent_tones=int(tones)), 3],
        )
        assert list(pulse.controller.check(placed, limits=controller)) == expected
        try:
            configured = place(system(controller))
        except ControllerLimitError as error:
            assert expected
            assert list(error.violations) == expected
        else:
            assert not expected
            assert list(pulse.controller.check(configured)) == []
