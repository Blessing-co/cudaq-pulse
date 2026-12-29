# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python's processor usage for resolved and unresolved link instances."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export

from tests.test_per_controller_links import _device, _lower, decode, two_rounds, with_unread_call


@pulse.kernel
def one_round(a):
    read = get_readout_line(a)
    output = get_drive_line(a)
    bit = readout(read, square(40, 0.1))
    drive(output, square(8, decode.submit([bit]).result()))


def usage(kernel, system):
    lowered = _lower(kernel, system)
    return rows(lowered)


def rows(lowered):
    report = lowered.controller_usage
    return {
        "processors": [
            {
                "controller": row.controller,
                "processor": processor.index,
                "calls": processor.calls_per_shot,
                "bytes": processor.bytes_per_shot,
                "peak": processor.peak_concurrent_calls,
                "ops": processor.op_count,
                "state": processor.state_bytes,
                "functions": {fn.function: fn.calls_per_shot for fn in processor.functions},
            }
            for row in report.controllers
            for processor in row.processors
        ],
        "off_board": report.off_board,
        "within_limits": report.within_limits,
        "controllers": [
            {"controller": row.controller, "model": row.model, "processors": len(row.processors)}
            for row in report.controllers
        ],
        "links": [
            {"controller": row.controller, "calls": row.calls_per_shot, "bytes": row.bytes_per_shot}
            for row in report.links
        ],
    }


def fixture():
    with_processors = _device(True, processors=True)
    without_processors = _device(True)
    single = pulse.compile(one_round, quantum_system=with_processors, schedule="asap").lower(
        with_processors.qudits[0]
    )
    return {
        "target": export(with_processors),
        "cases": {
            "resolved": usage(two_rounds, with_processors),
            "unknown": usage(with_unread_call, with_processors),
            "off_board": usage(with_unread_call, without_processors),
            "zero_calls_on_second": rows(single),
        },
    }


if __name__ == "__main__":
    Path(__file__).with_name("controller_usage_placement.json").write_text(
        json.dumps(fixture(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
