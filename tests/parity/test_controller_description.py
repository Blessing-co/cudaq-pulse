# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the installed and file-based controller references with Python."""

import json
import warnings
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._target import export


def test_controller_description_matches_python(tmp_path):
    fixture = Path(__file__).with_name("controller_description.json")
    expected = json.loads(fixture.read_bytes())
    assert pulse.controller("reference.controller").as_dict() == expected["installed"]

    path = tmp_path / "box.toml"
    path.write_text(expected["valid_toml"], encoding="utf-8")
    loaded = pulse.controller(
        path,
        drive_lines=[0],
        readout_lines=[0],
        detectors={0: 1},
        peer_latency_cycles={1: 12},
    )
    assert loaded.as_dict() == expected["wired"]
    system = pulse.QuantumSystem.from_dict(
        {
            "name": "wired_lab",
            "qudits": expected["system_qudits"],
            "control_system": {
                "controllers": [loaded.as_dict() | {"instruction_cycles": 5}, {"drive_lines": [1]}],
                "links": {"fb": {"controllers": [0]}},
            },
        }
    )
    assert system.control_system.controllers[0].instruction_cycles == 5
    assert export(system)["carrier_ids"] == [0, 1]
    path.write_text(expected["edited_toml"], encoding="utf-8")
    reread = pulse.controller(path)
    assert {
        "version": reread.version,
        "instruction_cycles": reread.instruction_cycles,
    } == expected["reread"]

    path.write_bytes(expected["invalid_toml"].replace("\n", "\r\n").encode("utf-8"))
    with pytest.raises(pulse.QuantumSystemDefinitionError) as caught:
        pulse.controller(path)
    assert [
        {"path": p.path, "line": p.line, "message": p.message, "fix": p.fix or None}
        for p in caught.value.problems
    ] == expected["diagnostics"]
    assert all(p.file == str(path.resolve()) for p in caught.value.problems)


def test_system_reads_report_each_installed_controller_version_mismatch_once(tmp_path):
    expected = json.loads(Path(__file__).with_name("controller_description.json").read_bytes())
    reference = expected["upgrade_notice"]
    saved = expected["installed"] | {
        "version": reference["file_version"],
        "drive_lines": [0],
        "instruction_cycles": 7,
    }
    other = {"drive_lines": [1]}
    data = {
        "name": "controller_upgrade",
        "qudits": expected["system_qudits"],
        "control_system": {"controllers": [saved, other]},
    }
    path = tmp_path / "system.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.warns(pulse.UpgradeNotice) as reported:
        system = pulse.QuantumSystem.load(path)
    (notice,) = reported
    assert isinstance(notice.message, pulse.PulseWarning)
    assert str(notice.message) == reference["file_message"].format(file=path)
    controller = system.control_system.controllers[0]
    assert (controller.version, controller.instruction_cycles) == (reference["file_version"], 7)

    with warnings.catch_warnings():
        warnings.simplefilter("error", pulse.UpgradeNotice)
        pulse.QuantumSystem.from_dict(data)
        versions = (
            {"version": expected["installed"]["version"]},
            {"version": None},
            {"model": None},
            {"model": "unknown.controller"},
        )
        for settings in versions:
            data["control_system"]["controllers"] = [saved | settings, other]
            pulse.QuantumSystem.from_dict(data)

    saved = saved | {"version": reference["inline_version"]}
    data["control_system"]["controllers"] = [other, saved]
    with pytest.warns(pulse.UpgradeNotice) as reported:
        pulse.QuantumSystem.from_dict(data)
    (notice,) = reported
    assert isinstance(notice.message, pulse.PulseWarning)
    assert str(notice.message) == reference["inline_message"]

    path.write_text(json.dumps(data), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", pulse.UpgradeNotice)
        pulse.QuantumSystem.load(path)
