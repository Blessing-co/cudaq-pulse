# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check Python waveform and controller reference data without rewriting the fixtures."""

import json
from pathlib import Path

import pytest
from cudaq_pulse import InvalidValueError
from cudaq_pulse.controller import sample_waveform

from tests.parity import (
    make_named_broadcast_calibration_golden,
    make_named_drive_calibration_golden,
    make_schedule_usage_golden,
    make_waveform_area_broadcast_golden,
    make_waveform_area_golden,
    make_waveform_area_retargeting_golden,
    make_waveform_memory_scope_golden,
)

# Absolute scalar tolerances and (absolute, relative) frequency tolerances.
# Use the target's relative tolerance for frequencies derived by LAPACK.
FIXTURES = (
    ("waveform_area.json", make_waveform_area_golden.fixture, (1e-13, (1e-5, 1e-12))),
    (
        "waveform_area_broadcast.json",
        make_waveform_area_broadcast_golden.fixtures,
        (1e-12, (1e-5, 0)),
    ),
    (
        "waveform_area_retargeting.json",
        make_waveform_area_retargeting_golden.fixture,
        (1e-12, (1e-5, 1e-12)),
    ),
    (
        "named_drive_calibration.json",
        make_named_drive_calibration_golden.fixture,
        (1e-12, (0, 1e-12)),
    ),
    (
        "named_broadcast_calibration.json",
        make_named_broadcast_calibration_golden.fixture,
        (1e-12, (1e-5, 0)),
    ),
    ("waveform_memory_scope.json", make_waveform_memory_scope_golden.fixture, None),
    ("schedule_usage.json", make_schedule_usage_golden.fixture, None),
)


def _assert_reference(actual, expected, tolerances, path=()):
    assert type(actual) is type(expected), path
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            _assert_reference(actual[key], value, tolerances, (*path, key))
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for index, (value, reference) in enumerate(zip(actual, expected, strict=True)):
            _assert_reference(value, reference, tolerances, (*path, index))
    elif isinstance(expected, float):
        scalar, frequency = tolerances
        is_frequency = any(key in ("frequency_hz", "readout_tone_frequencies") for key in path)
        absolute, relative = frequency if is_frequency else (scalar, 0)
        assert actual == pytest.approx(expected, abs=absolute, rel=relative), path
    else:
        assert actual == expected, path


@pytest.mark.parametrize(
    ("name", "regenerate", "tolerances"), FIXTURES, ids=[name for name, _, _ in FIXTURES]
)
def test_waveform_fixture_matches_python(name, regenerate, tolerances):
    expected = json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
    generated = regenerate()
    if name == "named_broadcast_calibration.json":
        # The writer identifies the current package build in both descriptions.
        # Compare their content independently of that build stamp.
        for key in ("consistent_system", "inconsistent_system"):
            assert generated[key].pop("written_by").startswith("cudaq-pulse ")
            assert expected[key].pop("written_by").startswith("cudaq-pulse ")
    actual = json.dumps(generated, sort_keys=True, allow_nan=False)
    if tolerances is None:
        assert actual == json.dumps(expected, sort_keys=True, allow_nan=False)
    else:
        _assert_reference(json.loads(actual), expected, tolerances)


def test_waveform_sample_offsets_match_python():
    fixture = Path(__file__).with_name("waveform_sample_offsets.json")
    for case in json.loads(fixture.read_bytes()):
        num, den = case["rate"]
        node, duration, rate = case["node"], case["duration"], num / den
        sampled = sample_waveform(node, duration, rate, at=case["at"])
        assert sampled.real.tolist() == pytest.approx(case["samples"]["re"], abs=1e-15, rel=0)
        assert sampled.imag.tolist() == pytest.approx(case["samples"]["im"], abs=1e-15, rel=0)
        assert (sampled != sample_waveform(node, duration, rate)).any(), case["name"]
        for invalid in (-0.1, 1.0, float("nan"), float("inf")):
            with pytest.raises(InvalidValueError, match="at must be at least 0 and less than 1"):
                sample_waveform(node, duration, rate, at=invalid)
