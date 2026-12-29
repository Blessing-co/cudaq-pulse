# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._target import export as export_target

PARITY = Path(__file__).parent


def snapshot(spec, name, layout):
    path = PARITY / "systems" / "calibration.json"
    calibration = json.loads(path.read_text(encoding="utf-8"))["calibrations"]["definitions"]
    definitions = {key: "\n".join(lines) for key, lines in calibration.items()}
    original = pulse.quantum_system(spec).replace(mlir_definitions=definitions)
    variant = original.replace(name=name, layout=layout)
    gate = variant.gate("gate")

    @pulse.kernel
    def play(first: pulse.Qudit, second: pulse.Qudit):
        gate(first)
        drive(get_drive_line(second), square(60, 0.15))

    first, last = variant.qudits[0], variant.qudits[-1]
    caller = pulse.compile(play).lower(first, last)
    assert caller.quantum_system.name == name
    with pytest.raises(pulse.QuantumSystemMismatchError):
        pulse.compile(play).lower(first, original.qudits[0])

    serialized = variant.as_dict()
    assert serialized["calibrations"]["definitions"] == calibration
    assert "calibration" not in serialized and "measurement_run" not in serialized
    assert variant.calibration is None
    assert export_target(variant)["system_format"] == serialized["format"]
    reloaded = pulse.QuantumSystem.from_dict(serialized)
    assert reloaded.mlir_definitions == definitions
    assert reloaded.name == variant.name and reloaded.layout == variant.layout
    assert first.quantum_system is variant and last.quantum_system is variant
    assert variant.replace(name="again").source == name + ".replace()"
    assert variant.replace(layout=[layout[1]]).name == name
    problems = []
    for bad in ([layout[0], layout[0], 999], []):
        with pytest.raises(pulse.QuantumSystemDefinitionError) as error:
            original.replace(layout=bad)
        problems.append([[problem.path, problem.value] for problem in error.value.problems])
    with pytest.raises(pulse.InvalidValueError) as error:
        original.replace(name="")

    return {
        "spec": spec,
        "name": variant.name,
        "layout": list(variant.layout),
        "source": variant.source,
        "original_layout": list(original.layout),
        "original_calibrated": original.calibration is not None,
        "frequencies_hz": variant.qudit_freq.tolist(),
        "drives": sorted(
            [event.qudit, event.end - event.start]
            for event in caller.schedule
            if event.kind == "drive"
        ),
        "layout_problems": problems,
        "empty_name": str(error.value),
    }


def test_system_name_and_layout_replacement():
    path = PARITY / "fixtures" / "system_name_layout_replacement.json"
    fixtures = json.loads(path.read_text(encoding="utf-8"))
    for expected in fixtures:
        assert snapshot(expected["spec"], expected["name"], expected["layout"]) == expected
