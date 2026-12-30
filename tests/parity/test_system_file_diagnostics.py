# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python oracle for file-based system diagnostics checked by Rust."""

import json
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest

FIXTURE = Path(__file__).with_name("fixtures") / "frontend_system_file_diagnostics.json"
CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_system_file_diagnostics_match_rust_oracle(tmp_path, case):
    path = tmp_path / case["filename"]
    path.write_text(case["text"], encoding="utf-8")
    lines = path.read_text(encoding="utf-8").split("\n")
    with pytest.raises(pulse.QuantumSystemDefinitionError) as caught:
        pulse.QuantumSystem.load(path)
    path.write_text("", encoding="utf-8")

    error = caught.value
    assert error.location == error.problems[0]
    for problem, expected in zip(error.problems, case["problems"], strict=True):
        if sys.version_info >= (3, 13):
            expected = expected | expected.get("python_3_13_or_later", {})
        assert problem.file == str(path)
        assert problem.path == expected["path"]
        assert problem.line == expected["line"]
        assert problem.column == expected["column"]
        source = lines[problem.line - 1].strip() if problem.line <= len(lines) else ""
        assert problem.source == source
        if "message" in expected:
            assert problem.message == expected["message"]
        if "value" in expected:
            assert problem.value == expected["value"]
        if expected.get("value_is_unset"):
            assert problem.value is pulse.Problem.UNSET
