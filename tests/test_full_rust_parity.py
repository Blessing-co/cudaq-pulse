# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The full Rust parity report can enforce static coverage on request."""

import json
import runpy
import tomllib
from pathlib import Path

import pytest

from tests._sources import whole_tree

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not whole_tree(), reason="requires the Rust parity tool and source inventory")
def test_partial_opcode_log_only_blocks_strict_parity(tmp_path, capsys):
    main = runpy.run_path(str(ROOT / "tools/check-full-parity.py"))["main"]
    schema = tomllib.loads((ROOT / "core/schema/packed.toml").read_text(encoding="utf-8"))
    opcodes = sorted(row["value"] for row in schema["opcodes"])
    log = tmp_path / "builder.log"
    log.write_text(f"packed-opcodes partial {json.dumps(opcodes[:1])}\n", encoding="utf-8")
    args = ["--root", str(ROOT), "--builder-log", str(log)]

    assert main(args) == 0
    report = capsys.readouterr()
    assert f"builder 1/{len(opcodes)}, macro awaiting test output" in report.out
    assert report.err == ""

    assert main([*args, "--strict"]) == 1
    strict = capsys.readouterr()
    assert strict.out == report.out
    assert f"E4: supplied builder log is missing opcodes {opcodes[1:]}" in strict.err
    assert "supplied macro log" not in strict.err
