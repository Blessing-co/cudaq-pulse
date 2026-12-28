# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python operation profiles for equivalent Rust scalar callbacks."""

import json
from pathlib import Path

from cudaq_pulse._controller_cost import analyze_callable
from cudaq_pulse._op_tables import _COUNTED


def straight(x: float, y: float) -> float:
    scale = 2.0 * 3.0
    return (x + y) * scale


def bounded_branch(x: int) -> int:
    total = x
    for index in range(2, 5):
        if total > index:
            total += index
        else:
            total *= x + index
    return total


def equal_branches(x: int) -> int:
    return x + 1 if x > 0 else x * 2


def nested_ranges(x: int) -> int:
    total = x
    for outer in range(-1, 1):
        for inner in range(1, 4):
            total += outer + inner
    return total


def fixture():
    result = {}
    for callback in (straight, bounded_branch, equal_branches, nested_ranges):
        summary = analyze_callable(callback, {})
        assert summary.runs_on_processor
        result[callback.__name__] = {
            "ops": {operation: summary.ops[operation] for operation in _COUNTED},
            "size": summary.size,
            "local_count": summary.local_count,
            "loop_count": summary.loop_count,
            "iteration_count": summary.iteration_count,
            "unrolled_size": summary.unrolled_size,
            "uses": sorted(operation.value for operation in summary.uses),
        }
    return result


if __name__ == "__main__":
    Path(__file__).with_name("classical_static_cost.json").write_text(
        json.dumps(fixture(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
