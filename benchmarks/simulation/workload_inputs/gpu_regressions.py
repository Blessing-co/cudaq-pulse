# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Invoke the Pulse GPU regression workloads with an external capture hook.

Run with the matching checkout on PYTHONPATH so the workload definitions come
from its tests. The caller installs and removes the GPU execution capture hook.
These functions leave state evolution and any offline substitute to that hook.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import cudaq_pulse as pulse

from tests.runtime import test_8qubit_gpu as ladder
from tests.runtime import test_batched_branches_gpu as branches
from tests.runtime import test_concurrent_runs_gpu as trains

PULSE_TRAIN_COUNT = trains._RUNS


def eight_qubit_ladder() -> None:
    """Run the full 256-amplitude ladder regression with its checked-in steps."""
    ladder.test_8qudit_single_qudit_excitation()


def pulse_train(index: int, *, operators: str) -> pulse.SimulationResult:
    """Run one indexed member of the concurrent 160-pulse regression."""
    with patch.dict(os.environ, CUDAQ_PULSE_GPU_OPERATORS=operators):
        return pulse.simulate(trains._lowered(index), backend="gpu")


def concurrent_pulse_trains(*, operators: str) -> tuple[pulse.SimulationResult, ...]:
    """Capture the concurrent regression's distinct input programs in index order."""
    return tuple(pulse_train(i, operators=operators) for i in range(PULSE_TRAIN_COUNT))


def batched_branches(*, levels: int, t1_us: float, operators: str) -> pulse.SimulationResult:
    """Run the regression's batched arm with its original 100 shots and seed.

    To collect the later intervals offline, the caller may continue each window
    using the test suite's CPU reference integration. Any state derived from that
    continuation must be identified as CPU-derived in capture metadata.
    """
    with patch.dict(os.environ, CUDAQ_PULSE_GPU_OPERATORS=operators):
        lowered = branches.on(branches._target(t1_us), branches._rounds, *branches.Q[:2])
        return pulse.simulate(lowered, backend="gpu", levels=levels, shots_count=100, seed=4)
