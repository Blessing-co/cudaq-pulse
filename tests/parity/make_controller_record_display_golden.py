# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python Display evidence for Rust classical resource records."""

import json
from pathlib import Path

from cudaq_pulse.controller import FunctionCost, FunctionUsage, LimitExceeded, OpCounts


def cases():
    cost = FunctionCost(
        "fold'µ",
        OpCounts(add=4, branch=2),
        9,
        1,
        1,
        ("first_helper",),
        ('unsupported "source"',),
        iteration_count=2,
        unrolled_size=15,
        _used={"add": "fold, line 3", "branch": "fold, line 4"},
    )
    recorded = FunctionUsage(
        function="fold'µ",
        link="host's wire",
        op_count=15,
        unrolled=True,
        state_bytes=24,
        request_bytes=36,
        answer_bytes=32,
        compute_cycles=7,
        compute_ns=1e-5,
        max_latency_ns=250.0,
        calls_per_shot=3,
        cost=cost,
    )
    numbered = FunctionUsage(
        function="bare",
        link=7,
        op_count=0,
        unrolled=False,
        state_bytes=0,
        request_bytes=24,
        answer_bytes=24,
        compute_cycles=0,
        compute_ns=-0.0,
        max_latency_ns=0.0,
        calls_per_shot=0,
        cost=FunctionCost("bare", OpCounts(), 0, 0, 0, (), ()),
    )
    return {
        "function cost": cost,
        "empty function cost": numbered.cost,
        "named-link use": recorded,
        "numeric-link use": numbered,
        "count limit": LimitExceeded("link 'station'@2", "slots", 3, 1, "slots"),
        "latency limit": LimitExceeded("fit__1", "max_latency_ns", 0.12500001, -0.0, "ns"),
    }


def display_fixture():
    return {name: str(value) for name, value in cases().items()}


def main():
    Path(__file__).with_name("controller_record_display.json").write_text(
        json.dumps(display_fixture(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
