# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the Rust tuning reference tied to Python's models and eigensolver."""

import json
from pathlib import Path

import numpy as np
import pytest
from cudaq_pulse import QuantumSystem, QuantumSystemDefinitionError
from cudaq_pulse._target import export

from tests.parity.make_tuning_curves_golden import capture


def compare_tuning_results(actual, expected, fields, *, tolerance, relative=0.0):
    for field in fields:
        np.testing.assert_allclose(
            actual.pop(field), expected.pop(field), atol=tolerance, rtol=relative, err_msg=field
        )


def test_tuning_curves_fixture_matches_python():
    path = Path(__file__).with_name("tuning_curves.json")
    expected = json.loads(path.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(capture(), allow_nan=False))

    actual_flux = actual["flux"]
    expected_flux = expected["flux"]
    for observed, reference in zip(
        actual_flux.pop("points"), expected_flux.pop("points"), strict=True
    ):
        assert observed[0] == reference[0]
        assert observed[1:3] == pytest.approx(reference[1:3], abs=0.01, rel=0.0)
        assert observed[3] == pytest.approx(reference[3], abs=1e-9, rel=0.0)

    circuit = actual["circuit"]
    circuit_reference = expected["circuit"]
    compare_tuning_results(
        circuit,
        circuit_reference,
        ("energies", "ej_hz", "f01_hz", "f12_hz", "anharmonicity_hz"),
        tolerance=0.01,
    )
    compare_tuning_results(circuit, circuit_reference, ("charge", "inverse"), tolerance=1e-9)
    compare_tuning_results(circuit, circuit_reference, ("curvature",), tolerance=0.0, relative=1e-8)

    pair = actual["pair"]
    pair_reference = expected["pair"]
    compare_tuning_results(
        pair,
        pair_reference,
        ("hamiltonian", "exchange", "j_qq", "zz", "gap", "splitting", "frequency"),
        tolerance=0.01,
    )
    for observed, reference in zip(
        pair.pop("spectrum"), pair_reference.pop("spectrum"), strict=True
    ):
        assert observed[:2] == reference[:2]
        assert observed[2] == pytest.approx(reference[2], abs=0.01, rel=0.0)
    for observed, reference in zip(pair.pop("avoided"), pair_reference.pop("avoided"), strict=True):
        assert observed[0] == reference[0]
        assert observed[1] == pytest.approx(reference[1], abs=0.1, rel=0.0)
    fit, fit_reference = pair.pop("fit"), pair_reference.pop("fit")
    assert fit[0] == fit_reference[0]
    assert fit[1:] == pytest.approx(fit_reference[1:], abs=0.1, rel=0.0)

    compare_tuning_results(actual["system"], expected["system"], ("flux_hz",), tolerance=0.01)
    compare_tuning_results(actual, expected, ("phased",), tolerance=1e-8)
    assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def test_explicit_charge_coupling_fixture_matches_python():
    from copy import deepcopy

    path = Path(__file__).with_name("charge_coupling.json")
    expected = json.loads(path.read_text(encoding="utf-8"))
    definition = expected["definition"]
    system = QuantumSystem.from_dict(definition)
    coupling = system.couplings[0]
    assert coupling.charge_coupling_hz == expected["serialized"][0]["charge_coupling_hz"]
    assert coupling.strength_hz == definition["couplings"][0]["strength_hz"]
    assert system.as_dict()["interactions"] == expected["serialized"]
    assert QuantumSystem.from_dict(system.as_dict()) == system

    empty_charge = deepcopy(definition)
    empty_charge["interactions"][0]["charge_coupling_hz"] = None
    bare = QuantumSystem.from_dict(empty_charge)
    assert "interactions" not in bare.as_dict()
    assert export(system) == export(bare)

    for case in expected["failures"]:
        with pytest.raises(QuantumSystemDefinitionError) as error:
            QuantumSystem.from_dict(definition | case["overrides"])
        assert [[p.path, p.message] for p in error.value.problems] == case["problems"], case["name"]
