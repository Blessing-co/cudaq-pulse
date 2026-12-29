# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recompute Python calibration and control-hardware Display oracles in memory."""

import json
from pathlib import Path

import pytest

from tests.parity import (
    make_calibration_record_display_golden,
    make_calibration_register_display_golden,
    make_controller_display_golden,
    make_controller_record_display_golden,
    make_coupling_calibration_display_golden,
    make_drive_readout_display_golden,
    make_electronics_display_golden,
    make_electronics_system_display_golden,
)

FIXTURES = (
    ("calibration_record_display.json", make_calibration_record_display_golden.display_fixture),
    ("calibration_register_display.json", make_calibration_register_display_golden.display_fixture),
    ("controller_display.json", make_controller_display_golden.display_fixture),
    ("controller_record_display.json", make_controller_record_display_golden.display_fixture),
    ("coupling_calibration_display.json", make_coupling_calibration_display_golden.display_fixture),
    ("drive_readout_display.json", make_drive_readout_display_golden.display_fixture),
    ("electronics_display.json", make_electronics_display_golden.display_fixture),
    ("electronics_system_display.json", make_electronics_system_display_golden.display_fixture),
)


def _canonical(value):
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)


@pytest.mark.parametrize(("name", "regenerate"), FIXTURES, ids=[name for name, _ in FIXTURES])
def test_control_display_fixture_matches_python(name, regenerate):
    expected = json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
    # Display text and the constructor fields are deterministic. Normalize
    # JSON formatting while preserving numbers, their types, and signed zero.
    assert _canonical(regenerate()) == _canonical(expected)
