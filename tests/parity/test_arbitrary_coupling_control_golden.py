# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np

from tests.parity.make_arbitrary_coupling_control_golden import FIXTURE, capture


def test_arbitrary_coupling_control_fixture_matches_python():
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    actual = capture()
    for result in (expected, actual):
        result["definition"].pop("written_by", None)
    for key, case in actual["cases"].items():
        np.testing.assert_allclose(
            case.pop("density"), expected["cases"][key].pop("density"), rtol=0, atol=2e-10
        )
    assert actual == expected
