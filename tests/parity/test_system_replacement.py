# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.quantum_systems import Coupling, ReadoutCrosstalk, ResidualZZ

PARITY = Path(__file__).parent


def fixture_document(name):
    return json.loads((PARITY / "systems" / name).read_text(encoding="utf-8"))


def definitions():
    lines = fixture_document("calibration.json")["calibrations"]["definitions"]["gate"]
    return {"gate": "\n".join(lines)}


def clocked_gate(period_fs):
    module = (
        "module attributes {pulse.control_system = "
        f"#pulse.control_system<clock_period_fs = {period_fs}>}} {{"
    )
    return {"gate": definitions()["gate"].replace("module {", module, 1)}


def snapshot():
    original = pulse.QuantumSystem.from_dict(fixture_document("readout-crosstalk.json"))
    original = original.replace(mlir_definitions=definitions())
    before = original.as_dict()

    qudits = dict(original.physical_qudits)
    qudits[0] = qudits[0].replace(frequency_hz=4.95e9)
    variant = original.replace(
        name="physical variant",
        qudits=qudits,
        couplings=[Coupling((0, 1), strength_hz=24e6)],
        residual_zz=[ResidualZZ((0, 2), rate_hz=413e3)],
        attribution="replacement attribution",
        layout=[2, 0],
        readout_crosstalk=[ReadoutCrosstalk(resonator_of=1, qudit=0, chi_hz=-21000.0)],
    )
    assert "frequencies" not in vars(variant)
    assert variant.mlir_definitions == original.mlir_definitions
    assert original.as_dict() == before
    serialized = variant.as_dict()
    reloaded = pulse.QuantumSystem.from_dict(serialized)
    assert reloaded.as_dict() == serialized

    controls = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0, 1, 2], readout_lines=[1, 2], clock_ghz=4)],
        max_concurrent_drives=2,
        max_concurrent_readouts=1,
    )
    configured = variant.replace(control_system=controls)
    assert configured.clock_ghz == 4
    assert configured.mlir_definitions == variant.mlir_definitions
    cleared = configured.replace(control_system=None, layout=None, frames="bare")
    assert cleared.control_system is None
    assert cleared.layout == (0, 1, 2)
    assert cleared.frequencies[0] == 4.95e9
    assert cleared.clock_ghz == 4

    alternate = pulse.QuantumSystem.from_dict(
        {
            "name": "oscillator model",
            "qudits": before["qudits"],
            "model": {"kind": "oscillator", "levels": {"0": 4}},
        }
    )
    modeled = variant.replace(model=alternate.model)
    assert modeled.replace(model=None).as_dict()["model"] is None

    locked = original.replace(mlir_definitions=clocked_gate(500000))
    with pytest.raises(pulse.QuantumSystemDefinitionError, match="does not fit") as refused:
        locked.replace(clock_ghz=4)
    updated = locked.replace(clock_ghz=4, mlir_definitions=clocked_gate(250000))
    assert updated.mlir_definitions == clocked_gate(250000)
    assert not updated.replace(mlir_definitions={}).mlir_definitions

    with pytest.raises(pulse.QuantumSystemDefinitionError, match="takes every qudit") as incomplete:
        variant.replace(qudits={0: variant.physical_qudits[0]})

    wrong_indices = dict(original.physical_qudits)
    wrong_indices[0] = wrong_indices[0].replace(index=3)
    wrong_indices[1] = wrong_indices[1].replace(index=-1)
    with pytest.raises(pulse.QuantumSystemDefinitionError) as bad_indices:
        original.replace(qudits=wrong_indices)

    registered = pulse.quantum_system("transmon_surface17").replace(mlir_definitions=definitions())
    reference = registered.as_dict()
    assert "qudits" not in reference and reference["format"] == "cudaq-pulse.system/2"
    reloaded = pulse.QuantumSystem.from_dict(reference)
    assert reloaded.mlir_definitions == registered.mlir_definitions
    assert reloaded.calibration is not None
    carriers = dict(registered.physical_qudits)
    carriers[0] = carriers[0].replace(frequency_hz=carriers[0].frequency_hz + 10e6)
    registered_variant = registered.replace(qudits=carriers)
    assert registered.calibration is not None and registered_variant.calibration is None
    assert registered_variant.mlir_definitions == registered.mlir_definitions
    assert "calibration" not in registered_variant.as_dict()

    return {
        "physical": {
            "source": variant.source,
            "layout": list(variant.layout),
            "bare_hz": variant.qudit_freq.tolist(),
            "dressed_hz": [variant.frequencies[carrier] for carrier in range(3)],
            "residual_zz": serialized["residual_zz"],
            "readout_crosstalk": serialized["readout_crosstalk"],
        },
        "configured": {
            "clock_ghz": configured.clock_ghz,
            "control_system": configured.as_dict()["control_system"],
        },
        "modeled": modeled.as_dict()["model"],
        "clock_definition_paths": [problem.path for problem in refused.value.problems],
        "incomplete_qudit_paths": [problem.path for problem in incomplete.value.problems],
        "qudit_index_problems": [
            {key: getattr(problem, key) for key in ("path", "message", "value", "fix")}
            for problem in bad_indices.value.problems
        ],
        "registered": {
            "original_bare_hz": registered.qudit_freq[0],
            "changed_bare_hz": registered_variant.qudit_freq[0],
            "changed_dressed_hz": registered_variant.frequencies[0],
        },
    }


def test_system_replacement_matches_fixture():
    path = PARITY / "fixtures" / "system_replacement.json"
    assert snapshot() == json.loads(path.read_text(encoding="utf-8"))
