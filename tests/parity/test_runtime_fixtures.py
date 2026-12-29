# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recompute Python references for Rust runtime and example coverage."""

import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from cudaq_pulse._target import FORMAT

from tests._sources import whole_tree
from tests.parity.test_system_targets import _compare_derived

ROOT = Path(__file__).resolve().parents[2]

FIXTURES = (
    "adaptive_example",
    "backend_examples",
    "calibration_search",
    "calibration_search_constructors",
    "capture_guards",
    "cat_exchange",
    "cat_pump_idle",
    "classical_declaration_options",
    "classical_list_versions",
    "classical_static_cost",
    "classical_timeout",
    "detail_display",
    "drift_following",
    "emulation",
    "emulator_artifacts",
    "export_emulation_display",
    "idle_replacement",
    "idle_replacement_display",
    "isa_limits",
    "neutral_atom_guides",
    "operation_cost",
    "readout_paths",
    "returned_expectations",
    "system_crosstalk",
    "timeline",
    "unit_warning",
    "waveform_envelopes",
)


def compare_document_targets(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        if expected.get("format") == FORMAT:
            assert actual.pop("written_by").startswith("cudaq-pulse ")
            assert expected.pop("written_by").startswith("cudaq-pulse ")
            _compare_derived(actual.pop("derived_numeric"), expected.pop("derived_numeric"))
            return
        for key, value in expected.items():
            compare_document_targets(actual[key], value)
    elif isinstance(expected, list):
        for value, reference in zip(actual, expected, strict=True):
            compare_document_targets(value, reference)


GUIDE_FIXTURES = (
    "backend_coupling",
    "cat_target_guides",
    "hardware_composition",
    "neutral_electronics",
)


@pytest.mark.skipif(not whole_tree(), reason="needs the source tree's examples and guides")
@pytest.mark.parametrize("name", GUIDE_FIXTURES)
def test_guide_fixture_matches_python(name):
    generator = importlib.import_module(f"tests.parity.make_{name}_golden")
    if hasattr(generator, "fixtures"):
        fixtures = generator.fixtures()
    else:
        fixtures = {generator.GOLDEN.relative_to(ROOT): generator.fixture()}
    for filename, generated in fixtures.items():
        saved = (ROOT / filename).read_text(encoding="utf-8")
        if isinstance(generated, str):
            assert generated == saved, filename
            continue
        actual = json.loads(json.dumps(generated, allow_nan=False))
        reference = json.loads(saved)
        compare_document_targets(actual, reference)
        assert actual == reference, filename


@pytest.mark.skipif(not whole_tree(), reason="needs the source tree's reference fixtures")
def test_cat_memory_round_matches_python():
    from tests.parity.make_cat_memory_round_golden import GOLDEN, fixture

    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(fixture(), allow_nan=False))
    for case, reference in zip(actual, expected, strict=True):
        compare_calculated_values(case, reference, "probability", "photons", "reset_excitation")
    assert actual == expected


@pytest.mark.skipif(not whole_tree(), reason="needs the source tree's stabilized Cat example")
def test_stabilized_cat_matches_python():
    from tests.parity.make_stabilized_cat_golden import GOLDEN, fixture

    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(fixture(), allow_nan=False))
    # CPU solvers can accumulate different rounding across BLAS builds.
    tolerance = 1e-9
    for name in ("held", "eliminated"):
        for field in (
            "density",
            "code_density",
            "fock_density",
            "leakage",
            "fock_leakage",
            "photons",
            "parity",
        ):
            np.testing.assert_allclose(
                actual[name].pop(field),
                expected[name].pop(field),
                atol=tolerance,
                rtol=0,
                strict=True,
            )
    for name in ("left", "kept"):
        for field in ("storage_densities", "code_densities", "leakages"):
            np.testing.assert_allclose(
                actual["pump_fill"][name].pop(field),
                expected["pump_fill"][name].pop(field),
                atol=tolerance,
                rtol=0,
                strict=True,
            )
    compare_document_targets(actual, expected)
    assert actual == expected


def compare_calculated_values(actual, expected, *fields):
    for field in fields:
        value = actual.pop(field)
        reference = expected.pop(field)
        if reference is None:
            assert value is None, field
        else:
            assert value == pytest.approx(reference, abs=1e-12, rel=1e-12), field


def test_explicit_classical_versions_match_the_recorded_manifest():
    from tests.parity.make_classical_list_versions_golden import GOLDEN, decode_slice, fixed_pair

    fixture = json.loads(GOLDEN.read_text(encoding="utf-8"))
    expected = {version["name"]: version for version in fixture["versions"]}
    for version in (
        decode_slice.specialize(syndrome=2),
        decode_slice.specialize(syndrome=3),
        fixed_pair.specialize(),
    ):
        reference = expected[version.name]
        assert version._dispatch_key == reference["dispatch_key"]
        assert [argument.descriptor for argument in version.args] == reference["argument_types"]
        assert [result.descriptor for result in version.results] == reference["result_types"]


@pytest.mark.skipif(not whole_tree(), reason="needs the source tree's calibration protocol example")
def test_calibration_protocol_fixture_matches_python():
    from tests.parity.make_calibration_protocol_golden import GOLDEN, fixture

    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(fixture(), allow_nan=False))
    # Use the linked example's tolerance for numerical callback inputs and answers.
    for observed, reference in zip(
        [actual["chain"], *actual["search"]], [expected["chain"], *expected["search"]], strict=True
    ):
        for field in ("frequency_hz", "anharmonicity_hz"):
            assert observed["device"].pop(field) == pytest.approx(
                reference["device"].pop(field), abs=0.01, rel=0.0
            )
        for call, saved in zip(observed["calls"], reference["calls"], strict=True):
            for value, expected_value in zip(call["args"], saved["args"], strict=True):
                if "number" in expected_value:
                    assert value.pop("number") == pytest.approx(
                        expected_value.pop("number"), abs=1e-9, rel=1e-9
                    )
            assert call.pop("answer") == pytest.approx(saved.pop("answer"), abs=1e-9, rel=1e-9)
    assert actual == expected


@pytest.mark.skipif(not whole_tree(), reason="needs the source tree's reference fixtures")
def test_staggered_idle_fixture_matches_python():
    from tests.parity.make_idle_stagger_golden import GOLDEN, fixture

    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(list(fixture()), allow_nan=False))
    for observed, reference in zip(actual, expected, strict=True):
        # The writer records the installed build version in each system.
        assert observed["system"].pop("written_by").startswith("cudaq-pulse ")
        assert reference["system"].pop("written_by").startswith("cudaq-pulse ")
        for rate, saved in zip(observed.pop("rates"), reference.pop("rates"), strict=True):
            assert rate[:2] == saved[:2]
            if saved[2] is None:
                assert rate[2] is None
            else:
                assert rate[2] == pytest.approx(saved[2], abs=1e-8, rel=1e-12)
    assert actual == expected


@pytest.mark.skipif(not whole_tree(), reason="needs the source tree's reference fixtures")
def test_realtime_decoding_example_matches_python():
    from tests.parity.make_realtime_decoding_example_golden import GOLDEN, fixture

    _, _, recorded_output = GOLDEN.read_text(encoding="utf-8").partition("\n\n")
    assert fixture() == recorded_output


@pytest.mark.skipif(not whole_tree(), reason="needs the source tree's reference fixtures")
def test_control_system_comparison_example_matches_python():
    from tests.parity.make_control_systems_compared_golden import GOLDEN, fixture

    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(fixture(), allow_nan=False))
    for derived, saved in zip(actual["calibration"], expected["calibration"], strict=True):
        for key in ("anharmonicity_hz", "frame_hz"):
            assert derived.pop(key) == pytest.approx(saved.pop(key), abs=1e-3, rel=1e-12)
    for setup, saved in zip(actual["setups"], expected["setups"], strict=True):
        reset, probability, duration, idle_error = setup.pop("expected")
        saved_reset, saved_probability, saved_duration, saved_idle_error = saved.pop("expected")
        assert (reset, duration) == (saved_reset, saved_duration)
        assert (probability, idle_error) == pytest.approx(
            (saved_probability, saved_idle_error), abs=1e-10, rel=0.0
        )
    compare_calculated_values(actual, expected, "bare_idle_error")
    assert actual == expected


@pytest.mark.skipif(not whole_tree(), reason="needs the source tree's reference fixtures")
def test_controller_function_cost_fixture_matches_python():
    # Keep the callback source names generated by running the module as __main__.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.parity.make_controller_function_cost_golden",
            "--check",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )


@pytest.mark.skipif(not whole_tree(), reason="needs the source tree's reference fixtures")
@pytest.mark.parametrize("name", FIXTURES)
def test_runtime_fixture_matches_python(name):
    if name == "timeline":
        pytest.importorskip("matplotlib")
    generator = importlib.import_module(f"tests.parity.make_{name}_golden")
    fixture = getattr(generator, "GOLDEN", Path(__file__).with_name(f"{name}.json"))
    expected = json.loads(fixture.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(generator.fixture(), allow_nan=False))
    if name == "idle_replacement":
        generator.check_reference(actual, expected)
        return
    if name == "adaptive_example":
        compare_calculated_values(actual, expected, "tracking_error_hz", "check_population")
        for branch, reference in zip(actual["branches"], expected["branches"], strict=True):
            compare_calculated_values(branch, reference, "probability")
        for estimate, reference in zip(actual["estimates"], expected["estimates"], strict=True):
            compare_calculated_values(estimate, reference, "value", "uncertainty")
    if name == "classical_timeout":
        assert actual.pop("late_population") == pytest.approx(
            expected.pop("late_population"), abs=1e-12, rel=0.0
        )
    if name == "returned_expectations":
        # The exact ensemble weights accumulate floating-point path probabilities.
        first, (second,), constant = actual.pop("counts")
        reference_first, (reference_second,), reference_constant = expected.pop("counts")
        assert constant is reference_constant is None
        assert (first, second) == pytest.approx(
            (reference_first, reference_second), rel=1e-12, abs=1e-12
        )
    if name == "emulator_artifacts":
        for program, reference in expected["programs"].items():
            generated = actual["programs"][program]["target"]["derived_numeric"]["line_tones"]
            recorded = reference["target"]["derived_numeric"]["line_tones"]
            # LAPACK can move the last few digits of a derived transition.
            for tone, saved in zip(generated, recorded, strict=True):
                assert tone.pop("frequency_hz") == pytest.approx(
                    saved.pop("frequency_hz"), rel=1e-12, abs=0.0
                ), program
    if name == "drift_following":
        compare_calculated_values(actual["model"], expected["model"], "anharmonicity_hz")
        for batch, reference in zip(actual["trace"], expected["trace"], strict=True):
            compare_calculated_values(
                batch, reference, "fixed_error", "tracking_error", "mean_hz", "sigma_hz"
            )
    if name == "system_crosstalk":
        for case, reference in zip(actual["cases"], expected["cases"], strict=True):
            compare_calculated_values(case, reference, "crossed", "plain")
    if name == "waveform_envelopes":
        for samples, reference in zip(actual, expected, strict=True):
            generated = samples.pop("samples")
            recorded = reference.pop("samples")
            assert generated.keys() == recorded.keys()
            for quadrature in generated:
                assert generated[quadrature] == pytest.approx(
                    recorded[quadrature], abs=1e-12, rel=0.0
                )
    assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
