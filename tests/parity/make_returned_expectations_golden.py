# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python return values, uncertainty, and weights on one schedule."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.ops import expectation

from tests.parity.make_simulation_ensemble_goldens import SYSTEM, pauli_z


@pulse.kernel
def returned_expectations(q):
    line = get_drive_line(q)
    drive(line, square(8, 0.0))
    first = expectation(q, pauli_z)
    wait(line, 32)
    second = expectation(q, pauli_z)
    return first, [second], 7


@pulse.kernel
def mixed_return(q):
    readout_line = get_readout_line(q)
    measured = readout(readout_line, square(16, 0.05))
    mean = expectation(q, pauli_z)
    return measured, mean


def cutoff_diagnostic(result):
    try:
        _ = result.returned
    except pulse.ExecutionError as error:
        assert error.location is None
        return {
            "kind": type(error).__name__,
            "code": getattr(error, "code", None),
            "location": None,
            "problems": [{"message": item.message, "fix": item.fix} for item in error.problems],
            "exact_message": str(error),
        }
    raise AssertionError("the returned value should be outside the window")


def fixture():
    qudit = SYSTEM.qudits[0]
    result = pulse.simulate(returned_expectations, qudit, levels=2, dt_ns=0.05)
    sampled = pulse.simulate(mixed_return, qudit, levels=2, dt_ns=0.05, shots_count=3, seed=7)
    truncated = pulse.simulate(returned_expectations, qudit, levels=2, dt_ns=0.05, t_end=5.0)
    truncated_measurement = pulse.simulate(
        mixed_return, qudit, levels=2, dt_ns=0.05, shots_count=3, seed=7, t_end=1.0
    )
    return {
        "returned": result.returned,
        "errors": result.errors,
        "counts": result.counts,
        "sampled": [sampled.returned[0].tolist(), sampled.returned[1]],
        "sampled_errors": sampled.errors,
        "sampled_counts": sampled.counts,
        "expectation_cutoff": cutoff_diagnostic(truncated),
        "measurement_cutoff": cutoff_diagnostic(truncated_measurement),
    }


if __name__ == "__main__":
    Path(__file__).with_name("returned_expectations.json").write_text(
        json.dumps(fixture(), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
