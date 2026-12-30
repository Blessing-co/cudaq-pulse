# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recompute both Python drift references consumed by Rust."""

import json

import pytest

from tests._sources import whole_tree
from tests.parity.make_drift_golden import FIXTURES, check_reference


@pytest.mark.skipif(not whole_tree(), reason="needs the checkout's locked NumPy for seeded paths")
@pytest.mark.parametrize(("path", "generate"), FIXTURES, ids=[path.name for path, _ in FIXTURES])
def test_drift_fixture_matches_python(path, generate):
    check_reference(path, json.loads(json.dumps(generate(), allow_nan=False)))
