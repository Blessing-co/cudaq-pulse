# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recompute Python calibration, controller configuration, and placement oracles."""

import json
from pathlib import Path

import pytest
from cudaq_pulse._target import canonical_bytes

from tests.parity import (
    make_calibration_loop_golden,
    make_classical_link_settings_golden,
    make_control_configuration_golden,
    make_controller_line_records_golden,
    make_controller_link_limits_golden,
    make_controller_scalar_settings_golden,
    make_coupling_line_configuration_golden,
    make_multi_controller_system_golden,
    make_named_multicontroller_lines_golden,
)

FIXTURES = (
    ("calibration_loop_behavior.json", make_calibration_loop_golden.fixture),
    ("classical_link_settings.json", make_classical_link_settings_golden.configuration_fixture),
    ("control_configuration.json", make_control_configuration_golden.configuration_fixture),
    ("controller_line_records.json", make_controller_line_records_golden.configuration_fixture),
    ("controller_link_limits.json", make_controller_link_limits_golden.configuration_fixture),
    (
        "controller_scalar_settings.json",
        make_controller_scalar_settings_golden.configuration_fixture,
    ),
    (
        "coupling_line_configuration.json",
        make_coupling_line_configuration_golden.configuration_fixture,
    ),
    ("multi_controller_system.json", make_multi_controller_system_golden.configuration_fixture),
    (
        "named_multicontroller_lines.json",
        make_named_multicontroller_lines_golden.configuration_fixture,
    ),
)


@pytest.mark.parametrize(("name", "regenerate"), FIXTURES, ids=[name for name, _ in FIXTURES])
def test_control_configuration_fixture_matches_python(name, regenerate):
    expected = json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
    actual = regenerate()
    assert canonical_bytes(actual) == canonical_bytes(expected)
