# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recompute Python timing and controller-placement references in memory."""

import json
import re
from pathlib import Path

import cudaq_pulse as pulse
import pytest

from tests.parity import (
    make_controller_instruction_placement_golden,
    make_controller_usage_placement_golden,
    make_exposure_golden,
    make_program_split_golden,
    make_scheduled_clocks_golden,
    make_scheduled_event_views_golden,
    make_scheduled_fine_delays_golden,
    make_scheduled_metadata_golden,
    make_timing_display_golden,
    make_timing_fields_golden,
)

FIXTURES = (
    ("scheduled_clocks.json", make_scheduled_clocks_golden.fixture),
    ("scheduled_event_views.json", make_scheduled_event_views_golden.fixture),
    ("scheduled_fine_delays.json", make_scheduled_fine_delays_golden.fixture),
    ("scheduled_metadata.json", make_scheduled_metadata_golden.fixture),
    ("timing_display.json", make_timing_display_golden.fixture),
    ("timing_fields.json", make_timing_fields_golden.fixture),
    ("program_split.json", make_program_split_golden.fixture),
    ("controller_instruction_placement.json", make_controller_instruction_placement_golden.fixture),
    ("controller_usage_placement.json", make_controller_usage_placement_golden.fixture),
    ("exposure.json", make_exposure_golden.fixture),
)

# Check the MLIR text exactly apart from derived carrier frequencies embedded in it.
_FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_MLIR_FREQUENCY = re.compile(
    rf"((?<=frequency_hz = ){_FLOAT}(?= : f64)"
    rf"|(?<=qudit_frequency_hz = \[){_FLOAT}(?:, {_FLOAT})*(?=\]))"
)

_COMPUTED = {"phase_rad", "first_sample", "last_sample", "gap_ns", "decay", "dephasing"}


def _assert_mlir(actual, expected, path):
    actual = _MLIR_FREQUENCY.split(actual)
    expected = _MLIR_FREQUENCY.split(expected)
    assert actual[::2] == expected[::2], path
    for values, reference in zip(actual[1::2], expected[1::2], strict=True):
        # The system target checks allow relative 1e-12 for derived frequencies.
        assert [float(value) for value in values.split(", ")] == pytest.approx(
            [float(value) for value in reference.split(", ")], rel=1e-12, abs=0
        ), path


def _assert_reference(actual, expected, path=()):
    assert type(actual) is type(expected), path
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            _assert_reference(actual[key], value, (*path, key))
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for index, (value, recorded) in enumerate(zip(actual, expected, strict=True)):
            _assert_reference(value, recorded, (*path, index))
    elif isinstance(expected, str) and path[-1] in ("mlir", "module"):
        _assert_mlir(actual, expected, path)
    elif isinstance(expected, float) and path[-1] == "frequency_hz":
        if "derived_numeric" in path:
            assert actual == pytest.approx(expected, rel=1e-12, abs=0), path
        else:
            assert actual == pytest.approx(expected, abs=1e-5, rel=0), path
    elif isinstance(expected, float) and any(part in _COMPUTED for part in path):
        assert actual == pytest.approx(expected, abs=1e-12, rel=0), path
    else:
        assert actual == expected, path


@pytest.mark.parametrize(("name", "regenerate"), FIXTURES, ids=[name for name, _ in FIXTURES])
def test_timing_placement_fixture_matches_python(name, regenerate):
    expected = json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(regenerate(), allow_nan=False))
    _assert_reference(actual, expected)


@pytest.mark.parametrize("duration", [100, 50 * pulse.ns], ids=["cycles", "time"])
def test_round_period_accepts_cycles_and_physical_time(duration):
    @pulse.kernel
    def rounds(carrier):
        line = get_drive_line(carrier)
        for _ in range(100):
            pulse.round_period(duration)
            drive(line, square(40, 0.1))

    expected = json.loads(Path(__file__).with_name("timing_fields.json").read_bytes())
    system = pulse.quantum_system("transmon_surface17", layout=[0])
    assert system.clock_ghz == 2.0
    scheduled = pulse.compile(rounds, quantum_system=system, unroll_threshold=0).lower(
        system.qudits[0]
    )
    actual = make_timing_fields_golden.timing_fields(scheduled)
    _assert_reference(json.loads(json.dumps(actual)), expected["fixed loop"]["timing"])
