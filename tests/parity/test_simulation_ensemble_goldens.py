# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the Rust measurement and expectation fixture tied to Python simulation."""

import json

import cudaq_pulse as pulse
import numpy as np
import pytest

from . import (
    make_amplified_iq_golden,
    make_relaxing_iq_golden,
    make_square_iq_golden,
    make_weighted_iq_golden,
)
from .make_simulation_display_golden import GOLDEN as DISPLAY_GOLDEN
from .make_simulation_display_golden import display_fixture
from .make_simulation_ensemble_goldens import (
    CODE_STATES_GOLDEN,
    DEFAULTS_GOLDEN,
    DIVERGENCE_GOLDEN,
    DYNAMICS_GOLDEN,
    GOLDEN,
    OPTIONS_GOLDEN,
    RECORDS_GOLDEN,
    SYSTEM,
    code_state_oracle,
    default_options_oracle,
    delayed_readout,
    divergence_oracle,
    option_case,
    option_results,
    oracle,
    record_oracle,
    swept_expectations,
    target_dynamics_oracle,
)

CASES = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]
IQ_CASES = (
    (make_square_iq_golden.GOLDEN, make_square_iq_golden.fixture),
    (make_weighted_iq_golden.GOLDEN, make_weighted_iq_golden.fixture),
    (make_amplified_iq_golden.GOLDEN, make_amplified_iq_golden.fixture),
    (make_relaxing_iq_golden.GOLDEN, make_relaxing_iq_golden.fixture),
    (make_relaxing_iq_golden.QUTRIT_GOLDEN, make_relaxing_iq_golden.qutrit_fixture),
    (make_relaxing_iq_golden.TRANSITION_GOLDEN, make_relaxing_iq_golden.transition_fixture),
)


def _assert_iq_reference(actual, expected, path=()):
    assert type(actual) is type(expected), path
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            _assert_iq_reference(actual[key], value, (*path, key))
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for index, (value, reference) in enumerate(zip(actual, expected, strict=True)):
            _assert_iq_reference(value, reference, (*path, index))
    elif isinstance(expected, float) and any(
        key in path for key in ("mean", "variance", "fourth", "probability_by_level")
    ):
        # Only computed statistics permit platform-level floating-point drift.
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12), path
    else:
        assert actual == expected, path


@pytest.mark.parametrize(("path", "regenerate"), IQ_CASES, ids=[path.stem for path, _ in IQ_CASES])
def test_simulation_iq_matches_python(path, regenerate):
    expected = json.loads(path.read_bytes())
    actual = json.loads(json.dumps(regenerate(), allow_nan=False))
    _assert_iq_reference(actual, expected)


def test_simulation_display_matches_python():
    actual = json.dumps(display_fixture(), indent=2, sort_keys=True) + "\n"
    assert actual == DISPLAY_GOLDEN.read_text(encoding="utf-8")


@pytest.mark.parametrize("expected", CASES, ids=lambda case: str(case["angle"]))
def test_ensemble_matches_python(expected):
    actual = oracle(expected["angle"])
    assert actual["measurements"] == expected["measurements"]
    np.testing.assert_allclose(actual["density"], expected["density"], atol=1e-9, rtol=0)
    for got, want in zip(actual["branches"], expected["branches"], strict=True):
        assert got[0] == want[0]
        assert got[1] == pytest.approx(want[1], abs=1e-9, rel=0)
        np.testing.assert_allclose(got[2], want[2], atol=1e-9, rtol=0)


def test_expectation_sweep_preserves_member_order_and_values():
    angles = np.array([case["angle"] for case in CASES])
    sweep = pulse.simulate(swept_expectations, SYSTEM.qudits[0], angles, levels=2, dt_ns=0.05)
    assert sweep.shape == angles.shape
    for result, case in zip(sweep, CASES, strict=True):
        density = np.array([complex(real, imag) for real, imag in case["density"]])
        np.testing.assert_allclose(result.density_matrix.flat, density, atol=1e-9, rtol=0)
        for actual, expected in zip(result.branches, case["branches"], strict=True):
            assert list(actual.levels) == expected[0]
            assert actual.probability == pytest.approx(expected[1], abs=1e-9, rel=0)
            np.testing.assert_allclose(actual.values, expected[2], atol=1e-9, rtol=0)


def test_simulation_options_match_python():
    expected = json.loads(OPTIONS_GOLDEN.read_text(encoding="utf-8"))
    results = option_results()
    for name, case in expected.items():
        actual = option_case(results[name])
        assert actual["dims"] == case["dims"]
        assert actual["times_ns"] == case["times_ns"]
        assert actual["measurements"] == case["measurements"]
        np.testing.assert_allclose(actual["density"], case["density"], atol=1e-9, rtol=0)
        for got, want in zip(actual["branches"], case["branches"], strict=True):
            assert got[0] == want[0]
            assert got[1] == pytest.approx(want[1], abs=1e-9, rel=0)

    exact, sampled = results["exact"], results["sampled"]
    assert exact.records.shape == (1, 1)
    assert sampled.records.shape == (1, 1)
    assert exact.records[0, 0] in {branch.levels[0] for branch in exact.branches}
    (branch,) = sampled.branches
    assert branch.probability == 1.0
    assert list(branch.levels) == sampled.records[0].tolist()
    # The result must be the exact conditional density for whichever level was drawn.
    conditioned = exact.postselect(lambda path: path.levels == branch.levels)
    np.testing.assert_allclose(
        sampled.density_matrix, conditioned.density_matrix, atol=1e-9, rtol=0
    )
    for name in ("mixed", "cutoff", "near_limit"):
        assert results[name].records is None


def test_simulation_defaults_match_python():
    expected = json.loads(DEFAULTS_GOLDEN.read_text(encoding="utf-8"))
    actual = default_options_oracle()
    for name, case in expected["cases"].items():
        observed = actual["cases"][name]
        assert observed["qudits"] == case["qudits"]
        observed, case = observed["options"], case["options"]
        assert observed["dims"] == case["dims"]
        assert observed["times_ns"] == case["times_ns"]
        np.testing.assert_allclose(observed["density"], case["density"], atol=1e-9, rtol=0)


def test_simulation_call_records_match_python():
    expected = json.loads(RECORDS_GOLDEN.read_bytes())
    actual = json.loads(json.dumps(record_oracle()))
    np.testing.assert_allclose(actual.pop("density"), expected.pop("density"), atol=1e-9, rtol=0)
    for (levels, probability), (want_levels, want_probability) in zip(
        actual.pop("branches"), expected.pop("branches"), strict=True
    ):
        assert levels == want_levels
        assert probability == pytest.approx(want_probability, abs=1e-9, rel=0)
    assert actual == expected


def test_code_state_qudits_and_cat_basis_match_python():
    expected = json.loads(CODE_STATES_GOLDEN.read_bytes())
    actual = json.loads(json.dumps(code_state_oracle()))
    for got, want in zip(actual.pop("projections"), expected.pop("projections"), strict=True):
        np.testing.assert_allclose(got.pop("density"), want.pop("density"), atol=1e-10, rtol=0)
        assert got.pop("leakage") == pytest.approx(want.pop("leakage"), abs=1e-10, rel=0)
        assert got == want
    for got, want in zip(actual.pop("cat_vectors"), expected.pop("cat_vectors"), strict=True):
        np.testing.assert_allclose(got.pop("vectors"), want.pop("vectors"), atol=1e-12, rtol=0)
        assert got == want
    assert actual == expected


def test_bare_simulation_target_dynamics_matches_python():
    fixture = json.loads(DYNAMICS_GOLDEN.read_text(encoding="utf-8"))
    observed = target_dynamics_oracle()
    assert observed["missing_echo"] == fixture["missing_echo"]
    assert observed["missing_carrier"] == fixture["missing_carrier"]
    assert observed["coarse_step_warnings"] == fixture["coarse_step_warnings"]
    assert len(observed["missing_echo"]) == 2
    expected = fixture["cases"]
    actual = observed["cases"]
    assert actual.keys() == expected.keys()
    assert len(actual) == 29
    for name, case in expected.items():
        assert actual[name]["qudits"] == case["qudits"]
        actual_options = actual[name]["options"]
        expected_options = case["options"]
        assert actual_options["dims"] == expected_options["dims"]
        assert actual_options["times_ns"] == expected_options["times_ns"]
        np.testing.assert_allclose(
            actual_options["density"], expected_options["density"], atol=1e-9, rtol=0
        )


def test_cpu_simulation_divergence_matches_python():
    expected = json.loads(DIVERGENCE_GOLDEN.read_text(encoding="utf-8"))
    assert divergence_oracle() == expected


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"shots_count": 0}, "shots_count must be a positive int"),
        ({"branches": "sampled"}, "pass shots_count"),
        ({"dt_ns": 0.0}, "dt_ns must be positive"),
        ({"dt_ns": float("nan")}, "dt_ns must be positive"),
        ({"dt_ns": float("inf")}, "dt_ns must be finite"),
        ({"accuracy": 0.0}, "accuracy must be a positive finite number"),
        ({"accuracy": 1e-10, "dt_ns": 0.05}, "got both dt_ns and accuracy"),
        ({"levels": 1}, "at least two"),
        ({"initial_state": [1, 0, 0]}, "must have shape"),
        ({"initial_state": [[1.002, 0], [0, -0.002]]}, "none below -0.001"),
        ({"initial_state": [[0.5, 0.502j], [-0.502j, 0.5]]}, "none below -0.001"),
    ],
)
def test_simulation_rejects_invalid_options(options, message):
    program = delayed_readout.lower(SYSTEM.qudits[0])
    with pytest.raises(pulse.InvalidValueError, match=message):
        pulse.simulate(program, **{"levels": 2, **options})


@pytest.mark.parametrize("integrator", ["rk1", "rk2", "magnus", "crank_nicolson"])
def test_cpu_simulation_rejects_gpu_integrators(integrator):
    program = delayed_readout.lower(SYSTEM.qudits[0])
    with pytest.raises(
        pulse.InvalidValueError, match=f"integrator='{integrator}' is for backend='gpu'"
    ):
        pulse.simulate(program, integrator=integrator)


@pytest.mark.parametrize("branches", ["all", "sampled"])
def test_simulation_seed_replays_sampling(branches):
    program = delayed_readout.lower(SYSTEM.qudits[0])
    common = dict(
        levels=2, initial_state=[0.5, 1j * np.sqrt(0.75)], shots_count=32, branches=branches
    )
    records = [
        pulse.simulate(program, seed=seed, **common).records
        for seed in (0, 0, 2**64 - 1, 2**64 - 1)
    ]
    np.testing.assert_array_equal(records[0], records[1])
    np.testing.assert_array_equal(records[2], records[3])
    assert not np.array_equal(records[0], records[2])
