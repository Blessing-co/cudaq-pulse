# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python oracle for diagnostic kinds, codes, and messages checked in Rust."""

import json
import warnings
from dataclasses import replace
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.classical import calibration
from cudaq_pulse.ops import (
    custom,
    custom_samples,
    drive,
    expectation,
    gaussian,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
    wait,
)
from cudaq_pulse.quantum_systems import ReadoutPulse, _registry

from examples.isa_lowering.toy_isa import toy_control_system, toy_qpu
from tests.parity.make_idle_active_reset_golden import fixture as idle_active_reset_fixture
from tests.parity.make_simulation_ensemble_goldens import SYSTEM, pauli_z
from tests.test_load import MODULE

FIXTURES = Path(__file__).with_name("fixtures")
EXPECTED = json.loads((FIXTURES / "frontend_diagnostics.json").read_bytes())


@pytest.mark.parametrize(
    "case",
    EXPECTED["controller_timing_entries"] + EXPECTED["controller_routing_entries"],
    ids=lambda case: case["id"],
)
def test_controller_limit_entries(case):
    error = pulse.controller.ControllerLimitError(case["violations"])
    assert list(error.exceeded) == case["entries"]


def test_controller_limit_accepts_supplied_entries():
    case = EXPECTED["controller_timing_entries"][0]
    error = pulse.controller.ControllerLimitError(case["violations"], system=True)
    original = str(error)
    custom = dict.fromkeys(error.exceeded[0])
    custom.update(limit="trigger_window", count=3)
    entries = (custom, *case["entries"])
    error.exceeded = entries
    assert error.exceeded is entries
    assert error.code == "controller_limit"
    assert str(error) == original


def test_pulse_error_displays_caller_supplied_problems():
    problem = pulse.Problem(
        "expected a positive gain", path="readout.gain", fix="use a gain above zero"
    )
    expected = EXPECTED["custom_frontend_diagnostic"]
    for error_class in (pulse.PulseError, pulse.QuantumSystemMismatchError):
        for name, problems in (("plain", ()), ("with_problems", (problem,))):
            error = error_class("calibration could not be applied", problems=problems)
            assert str(error) == expected[name]
            assert error.problems == problems


def test_caller_supplied_compilation_diagnostic_preserves_suggestions():
    expected = EXPECTED["caller_supplied_compilation_diagnostic"]
    cases = {
        "suggestion_only": pulse.CompilationError(
            "unknown pulse op: drve",
            code="unknown_name",
            fix="did you mean drive()?",
            did_you_mean="drive",
        ),
        "misspelling_only": pulse.CompilationError("unknown pulse op: drve", misspelled="drve"),
        "timing": pulse.TimingError(
            "unknown schedule policy: aspa",
            fix="use asap",
            did_you_mean="asap",
            misspelled="aspa",
        ),
    }
    for name, error in cases.items():
        assert {
            "code": error.code.value,
            "exact_message": str(error),
            "fix": error.fix,
            "did_you_mean": error.did_you_mean,
            "misspelled": getattr(error, "_misspelled", None),
        } == expected[name]


def test_caller_supplied_unsupported_diagnostic_prefers_first_located_problem():
    expected = EXPECTED["caller_supplied_unsupported_diagnostic"]
    unlocated = pulse.Problem("a controller is required", path="controller")
    located = pulse.Problem(
        "unknown route",
        path="routes",
        fix="choose a configured route",
        file="layout.py",
        line=7,
        column=3,
        source="route = unknown",
    )
    file_only = pulse.Problem("unsupported device", path="devices", file="later.py")
    column_without_line = pulse.Problem(
        "unsupported device", path="devices", file="later.py", column=3
    )
    for name, problems in (
        ("no_problems", ()),
        ("file_only", (file_only,)),
        ("column_without_line", (column_without_line,)),
        ("first_located", (unlocated, located, file_only)),
    ):
        error = pulse.UnsupportedError("routing is unavailable", problems=problems)
        if name == "first_located":
            error._traced_at = ("kernel.py", 2, "configure()", "shot")
        assert error.problems == problems
        assert getattr(error, "code", None) is None
        location = error.location
        position = None
        if location is not None:
            position = {
                key: getattr(location, key) for key in ("file", "line", "column", "source", "path")
            }
        assert {"exact_message": str(error), "location": position} == expected[name]


def test_definition_error_uses_a_custom_summary():
    problem = pulse.Problem(
        "expected a positive gain", path="readout.gain", fix="use a gain above zero"
    )
    expected = EXPECTED["system_definition_message"]
    for name, message, problems in (
        ("custom", "invalid readout settings", (problem,)),
        ("default", "", (problem,)),
        ("summary_only", "invalid readout settings", ()),
    ):
        error = pulse.QuantumSystemDefinitionError(message, problems=problems)
        assert str(error) == expected[name]
        assert error.problems == problems


@pytest.mark.parametrize(
    ("name", "options"),
    [("iq", {"iq": True}), ("sampled", {"branches": "sampled"})],
)
def test_expectation_simulation_refuses_incompatible_options(name, options):
    @pulse.kernel
    def measure_expectation(qudit):
        drive(get_drive_line(qudit), square(40, 0.025))
        return expectation(qudit, pauli_z)

    with pytest.raises(pulse.UnsupportedError) as failure:
        pulse.simulate(measure_expectation, SYSTEM.qudits[0], levels=2, shots_count=12, **options)
    assert str(failure.value) == EXPECTED["simulate_expectation_options"][name]
    assert failure.value.location is None
    assert not failure.value.problems


def calibration_gamma_prior(_system):
    calibration.t1_update(-0.0, 10.0, True, 5.0)


def calibration_gaussian_prior(_system):
    calibration.frequency_update(0.0, -1e-5, 1, 5.0, 0.0)


def compile_missing_value(system):
    @pulse.kernel
    def rabi(qudit: pulse.Qudit, amplitude: float):
        drive(get_drive_line(qudit), square(40, amplitude))

    pulse.compile(rabi).lower(system.qudits[0])


def compile_duplicate_qudit(system):
    @pulse.kernel
    def pair(first: pulse.Qudit, second: pulse.Qudit):
        drive(get_drive_line(first), square(40, 0.1))
        drive(get_drive_line(second), square(40, 0.1))

    qudit = system.qudits[0]
    pulse.compile(pair).lower(qudit, qudit)


def compile_cross_controller_outcome(_system):
    @pulse.kernel
    def flip_other(measured, other):
        source = get_readout_line(measured)
        destination = get_drive_line(other)
        outcome = readout(source, square(200, 0.05))
        sync(source, destination)
        if outcome:
            drive(destination, gaussian(40, 0.5, 10))

    qpu = toy_qpu()
    first, second = toy_control_system().controllers
    local = replace(first, supports=["play", "readout", "wait", "sync", "branch"])
    control = ControlSystem(controllers=[local, second], reference_clock_ghz=0.25)
    pulse.compile(flip_other, quantum_system=qpu, control_system=control).lower(
        qpu.qudits[0], qpu.qudits[2]
    )


def compile_unclocked_alignment(_system):
    @pulse.kernel
    def joint(a, b):
        first = get_drive_line(a)
        second = get_drive_line(b)
        drive(first, gaussian(40, 0.25, 10))
        sync(first, second)
        flat = square(40, 0.1)
        drive(first, flat)
        drive(second, flat)

    qpu = toy_qpu()
    control = ControlSystem(controllers=toy_control_system().controllers)
    pulse.compile(joint, quantum_system=qpu, control_system=control).lower(
        qpu.qudits[0], qpu.qudits[2]
    )


def compile_minimum_pulse(system):
    qudit = system.qudits[0]

    @pulse.kernel
    def short():
        line = get_drive_line(qudit)
        drive(line, square(16, 0.1))
        wait(line, 8)
        drive(line, square(16, 0.1))

    machine = ControlSystem(controllers=[Controller(clock_ghz=1.0, min_pulse_cycles=16)])
    pulse.compile(short, control_system=machine).lower()


def rolled_short_pulses(system):
    qudit = system.qudits[0]

    @pulse.kernel
    def short():
        line = get_drive_line(qudit)
        for _ in range(100_000):
            drive(line, square(16, 0.1))

    return short


def lower_minimum_pulse_rolled(system):
    machine = ControlSystem(controllers=[Controller(clock_ghz=2.0, min_pulse_cycles=64)])
    pulse.compile(rolled_short_pulses(system), control_system=machine).lower()


def test_explicit_minimum_pulse_check_matches_rolled_oracle():
    system = pulse.quantum_system("transmon_surface17")
    placed = pulse.compile(rolled_short_pulses(system)).lower()
    violations = pulse.controller.check(placed, limits=Controller(min_pulse_cycles=64))
    expected = EXPECTED["lower_minimum_pulse_rolled"]
    assert len(violations) == expected["violation_count"]
    assert list(violations[: len(expected["violation_prefix"])]) == expected["violation_prefix"]
    assert not pulse.controller.check(placed, limits=Controller(min_pulse_cycles=16))


def bounded_pulse_kernel(system):
    qudit = system.qudits[0]

    @pulse.kernel
    def bounded():
        drive_line = get_drive_line(qudit)
        readout_line = get_readout_line(qudit)
        drive(drive_line, square(8, 0.1))
        pulse.ops.sync(drive_line, readout_line)
        readout(readout_line, square(100, 0.05))
        pulse.ops.sync(drive_line, readout_line)
        drive(drive_line, square(8, 0.1))

    return bounded


def test_pulse_length_bounds_oracle():
    expected = EXPECTED["pulse_length_bounds"]
    system = pulse.quantum_system("transmon_surface17")
    bounded = bounded_pulse_kernel(system)
    options = {"schedule": "asap", "passes": ()}
    placed = pulse.compile(bounded, **options).lower()
    limits = Controller(min_pulse_cycles=16, max_pulse_cycles=16)
    assert list(pulse.controller.check(placed, limits=limits)) == expected["explicit"]
    assert not pulse.controller.check(placed, limits=Controller(max_pulse_cycles=100))
    own = Controller(clock_ghz=1.0, min_pulse_cycles=8, max_pulse_cycles=8)
    with pytest.raises(pulse.controller.ControllerLimitError) as raised:
        pulse.compile(bounded, control_system=ControlSystem(controllers=[own]), **options).lower()
    assert list(raised.value.violations) == expected["configured"]


def compile_duration_budget(system):
    @pulse.kernel(max_duration_cycles=100)
    def run(qudit: pulse.Qudit):
        line = get_drive_line(qudit)
        drive(line, square(80, 0.1))
        drive(line, square(80, 0.1))

    run.lower(system.qudits[0])


def compile_classical_deadline_location(system):
    @pulse.classical(max_latency_ns=1000, deadline_ns=800, name="tight")
    def tight(bits: pulse.Bits) -> pulse.Bits:
        return bits

    @pulse.kernel
    def run(qudit: pulse.Qudit):
        line = get_readout_line(qudit)
        result = readout(line, square(100, 0.05))
        tight.submit([result]).result()

    run.lower(system.qudits[0])


def resource_constrained_schedule_block(system):
    @pulse.kernel(schedule="asap")
    def own_schedule(qudit: pulse.Qudit):
        drive(get_drive_line(qudit), square(80, 0.1))

    @pulse.kernel
    def run(qudit: pulse.Qudit):
        own_schedule(qudit)

    pulse.compile(run, schedule="rcp").lower(system.qudits[0])


def flatten_schedule_block_budget(system):
    @pulse.kernel(schedule="asap", max_duration_cycles=100)
    def own_schedule(qudit: pulse.Qudit):
        drive(get_drive_line(qudit), square(80, 0.1))

    @pulse.kernel
    def run(qudit: pulse.Qudit):
        own_schedule(qudit)

    pulse.compile(run, flatten_schedules=True).lower(system.qudits[0])


def test_flattened_blocks_use_the_callers_policy():
    @pulse.kernel(schedule="asap")
    def own_schedule(qudit: pulse.Qudit):
        drive(get_drive_line(qudit), square(80, 0.1))

    @pulse.kernel
    def run(qudit: pulse.Qudit):
        own_schedule(qudit)

    qudit = pulse.quantum_system("transmon_surface17").qudits[0]
    for policy in ("rcp", "alap_rcp"):
        program = pulse.compile(run, schedule=policy, flatten_schedules=True).lower(qudit)
        [event] = program.schedule
        assert (event.kind, event.start_cycles, event.duration_cycles) == ("drive", 0, 80)


def classical_link_slot_overflow(system):
    @pulse.classical(max_latency_ns=1, name="f")
    def f(a: float, b: float) -> None:
        pass

    @pulse.kernel
    def run(qudit: pulse.Qudit):
        f.submit(0.1, 0.2)

    machine = ControlSystem(links={"host": pulse.Link(slot_bytes=32)})
    pulse.compile(run, control_system=machine).lower(system.qudits[0])


def record_assertion_location(system):
    @pulse.kernel
    def asserted_probe(q, rounds: int):
        if rounds <= 0:
            raise AssertionError("need a positive round count")
        drive(get_drive_line(q), square(40, 0.1))

    asserted_probe.lower(system.qudits[0], 0)


def compile_waveform_location(system):
    sigma = 0.0

    @pulse.kernel
    def gaussian_probe(q):
        line = get_drive_line(q)
        drive(line, gaussian(40, 0.1, sigma))

    gaussian_probe.lower(system.qudits[0])


def load_duplicate_carrier(system):
    pulse.load(MODULE, entry="round", qudits=[system.qudits[0], system.qudits[0]])


def load_missing_entry(system):
    pulse.load(MODULE, entry="missing", qudits=system.qudits[:2])


def load_overlapping_events(system):
    module = MODULE.replace("start_cycles = 16 : i64", "start_cycles = 0 : i64").replace(
        "%db1, %tb1 = pulse.drive %db, %w, %tb", "%db1, %tb1 = pulse.drive %da1, %w, %ta1"
    )
    pulse.load(module, entry="round", qudits=system.qudits[:2])


def load_unscheduled_entry(system):
    pulse.load(
        (FIXTURES / "load_width.mlir").read_bytes(),
        entry="shot",
        qudits=system.qudits[:2],
        values={"width": 16},
    )


def lookup_qudit_index(system):
    pulse.quantum_system(system.name, layout=[4, 5]).qudits[2]


def lookup_qudit_label(system):
    pulse.quantum_system(system.name, layout=[4, 5]).qudit("d6")


def lookup_omitted_qudit(system):
    pulse.quantum_system(system.name, layout=[4, 5]).qudit("D1")


def system_data_type(system):
    pulse.QuantumSystem.from_dict([1])


def inferred_system_missing(_system):
    @pulse.kernel
    def with_no_handles():
        pass

    with_no_handles.lower()


def inferred_system_mismatch(system):
    @pulse.kernel
    def with_two_systems(first: pulse.Qudit, second: pulse.Qudit):
        drive(get_drive_line(first), square(40, 0.2))
        drive(get_drive_line(second), square(40, 0.2))

    other = pulse.quantum_system(system.name, layout=[2, 0, 1])
    with_two_systems.lower(system.qudits[0], other.qudits[0])


def bound_system_mismatch(system):
    other = pulse.quantum_system(system.name, layout=[2, 0, 1])
    handle = other.qudits[0]

    @pulse.kernel
    def with_foreign_handle():
        drive(get_drive_line(handle), square(40, 0.2))

    pulse.compile(with_foreign_handle, quantum_system=system).lower()


def unknown_system_name(system):
    pulse.quantum_system("transmon_17")


def record_negative_duration(system):
    @pulse.kernel
    def run(qudit: pulse.Qudit):
        wait(get_drive_line(qudit), -1)

    run.lower(system.qudits[0])


def record_empty_envelope(system):
    @pulse.kernel
    def run(qudit: pulse.Qudit):
        drive(get_drive_line(qudit), custom_samples([]))

    run.lower(system.qudits[0])


def _flat_envelope(_):
    return 0.1


def record_oversized_envelope(system):
    @pulse.kernel
    def run(qudit: pulse.Qudit):
        drive(get_drive_line(qudit), custom(256, _flat_envelope))

    run.lower(system.qudits[0])


def record_incomplete_calibration(system):
    calibration = ReadoutPulse()

    @pulse.kernel
    def run(qudit: pulse.Qudit):
        readout(get_readout_line(qudit), calibration)

    run.lower(system.qudits[0])


def simulate_cpu_only_model(_system):
    system = pulse.quantum_system("atom_array:4:grid")

    @pulse.kernel
    def probe(q):
        drive(get_drive_line(q), square(16, 0.1))

    pulse.simulate(probe.lower(system.qudits[0]), backend="gpu")


def test_dressed_layout_warning_matches_python():
    expected = EXPECTED["simulate_dressed_layout_warning"]

    @pulse.kernel
    def wait_pair(a, b):
        wait(get_drive_line(a), 32)
        wait(get_drive_line(b), 32)

    for frames in ("dressed", "bare"):
        system = pulse.QuantumSystem.from_dict({**expected["system"], "frames": frames})
        program = pulse.compile(wait_pair, quantum_system=system).lower(
            system.qudits[0], system.qudits[1]
        )
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            pulse.simulate(program, backend="cpu")
        if frames == "bare":
            assert captured == []
        else:
            (warning,) = captured
            assert warning.category.__name__ == expected["kind"]
            assert isinstance(warning.message, pulse.PulseWarning)
            assert str(warning.message) == expected["exact_message"]


@pytest.mark.parametrize(
    "case",
    [
        calibration_gamma_prior,
        calibration_gaussian_prior,
        compile_missing_value,
        compile_duplicate_qudit,
        compile_cross_controller_outcome,
        compile_unclocked_alignment,
        compile_minimum_pulse,
        lower_minimum_pulse_rolled,
        compile_duration_budget,
        compile_classical_deadline_location,
        resource_constrained_schedule_block,
        flatten_schedule_block_budget,
        classical_link_slot_overflow,
        record_assertion_location,
        compile_waveform_location,
        load_duplicate_carrier,
        load_missing_entry,
        load_overlapping_events,
        load_unscheduled_entry,
        lookup_qudit_index,
        lookup_qudit_label,
        lookup_omitted_qudit,
        system_data_type,
        inferred_system_missing,
        inferred_system_mismatch,
        bound_system_mismatch,
        unknown_system_name,
        record_negative_duration,
        record_empty_envelope,
        record_oversized_envelope,
        record_incomplete_calibration,
        simulate_cpu_only_model,
    ],
    ids=lambda case: case.__name__,
)
def test_frontend_diagnostic_oracle(case):
    system = pulse.quantum_system("transmon_surface17")
    with pytest.raises((pulse.PulseError, TypeError)) as raised:
        case(system)
    error = raised.value
    expected = EXPECTED[case.__name__]
    assert type(error).__name__ == expected["kind"]
    assert getattr(error, "code", None) == expected["code"]
    if "message" in expected:
        assert expected["message"] in str(error)
    if "exact_message" in expected:
        assert str(error) == expected["exact_message"]
    if "fix" in expected:
        assert error.fix == expected["fix"]
    if "violation_prefix" in expected:
        prefix = expected["violation_prefix"]
        assert list(error.violations[: len(prefix)]) == prefix
        assert len(error.violations) == expected["violation_count"]
        assert list(error.exceeded) == expected["exceeded"]
        assert error.usage is None
    if "problems" in expected:
        assert [
            {"message": problem.message, "fix": problem.fix} for problem in error.problems
        ] == expected["problems"]
    if "location" in expected:
        location = error.location
        if expected["location"] is None:
            assert location is None
        else:
            assert Path(location.file).resolve() == Path(__file__).resolve()
            assert location.path == expected["location"]["path"]
            assert location.source == expected["location"]["source"]
            source_lines = Path(__file__).read_text(encoding="utf-8").splitlines()
            assert source_lines[location.line - 1].strip() == location.source


def test_unconfigured_process_system_diagnostic(monkeypatch):
    monkeypatch.delenv("CUDAQ_PULSE_QUANTUM_SYSTEM", raising=False)
    monkeypatch.setattr(_registry, "_factories", _registry._builtin_factories())
    with pytest.raises(pulse.NoProcessQuantumSystemError) as caught:
        pulse.quantum_system()

    error = caught.value
    expected = EXPECTED["no_process_system"]
    assert type(error).__name__ == expected["kind"]
    assert getattr(error, "code", None) == expected["code"]
    assert str(error) == expected["message"]
    assert error.location is expected["location"]
    assert list(error.problems) == expected["problems"]


@pytest.mark.parametrize(
    "expected", EXPECTED["emulation_host_failures"], ids=lambda case: str(case["status"])
)
def test_emulation_host_failure_diagnostic(expected):
    from cudaq_pulse.classical import emulation

    from tests.classical.test_emulation import _Status, decode, feedback

    system = pulse.quantum_system("transmon_surface17")
    lowered = pulse.compile(feedback).lower(system.qudits[0])
    inner = emulation.InProcess(lowered.classical, {"decode": decode.implementation})
    channel = _Status(inner, {"decode__1"}, expected["status"])

    with pytest.raises(pulse.ExecutionError) as raised:
        emulation.emulate(lowered, channel=channel, service_time="none", seed=1)

    error = raised.value
    assert type(error).__name__ == expected["kind"]
    assert_execution_metadata(error, expected)
    assert str(error) == expected["exact_message"]


def assert_execution_metadata(error, expected):
    assert getattr(error, "code", None) == expected["code"]
    assert error.location is expected["location"]
    assert [
        {"message": problem.message, "fix": problem.fix} for problem in error.problems
    ] == expected["problems"]


def test_emulation_response_mismatch_diagnostic():
    from cudaq_pulse.classical import emulation

    from tests.classical.test_emulation import _Replayed, decode, feedback

    system = pulse.quantum_system("transmon_surface17")
    lowered = pulse.compile(feedback).lower(system.qudits[0])
    inner = emulation.InProcess(lowered.classical, {"decode": decode.implementation})
    channel = _Replayed(inner, 1)

    with pytest.raises(pulse.ExecutionError) as raised:
        emulation.emulate(lowered, shots_count=2, channel=channel, service_time="none", seed=1)

    expected = EXPECTED["emulation_response_mismatch"]
    assert type(raised.value).__name__ == expected["kind"]
    assert_execution_metadata(raised.value, expected)
    assert str(raised.value) == expected["exact_message"]


def test_emulation_decoder_without_timeout_diagnostic():
    from cudaq_pulse.classical import emulation

    from tests.classical.fake_cudaq_qec import Decoders, answering
    from tests.classical.test_emulation import _decoded, _Status

    with answering(Decoders(d0=lambda bits: [1])):
        lowered, inner, name = _decoded(timeout=False)
        channel = _Status(inner, {name}, 4)
        with pytest.raises(pulse.ExecutionError) as raised:
            emulation.emulate(lowered, channel=channel, service_time="none", seed=1)

    expected = EXPECTED["emulation_decoder_without_timeout"]
    assert type(raised.value).__name__ == expected["kind"]
    assert_execution_metadata(raised.value, expected)
    # This kernel enqueues syndromes before polling for an answer.
    assert str(raised.value) == expected["message_template"].format(request_id=1)


def test_unsupported_emulation_interoperation_diagnostics():
    from cudaq_pulse.classical import emulation

    from tests.classical.test_emulation import feedback

    system = pulse.quantum_system("transmon_surface17")
    lowered = pulse.compile(feedback).lower(system.qudits[0])
    for name, call in (
        ("realtime_channel", lambda: emulation.RealtimeChannel("libcudaq-realtime.so")),
        ("device_call_text", lambda: emulation.device_call_text(lowered)),
    ):
        expected = EXPECTED["emulation_interoperation"][name]
        with pytest.raises(pulse.UnsupportedError) as raised:
            call()
        assert type(raised.value).__name__ == expected["kind"]
        assert getattr(raised.value, "code", None) is None
        assert str(raised.value) == expected["exact_message"]


def test_idle_active_reset_diagnostics_match_python():
    fixture = Path(__file__).with_name("idle_active_reset.json")
    expected = json.loads(fixture.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(idle_active_reset_fixture(), allow_nan=False))
    for (actual_levels, actual_prob), (expected_levels, expected_prob) in zip(
        actual.pop("branches"), expected.pop("branches"), strict=True
    ):
        assert actual_levels == expected_levels
        assert actual_prob == pytest.approx(expected_prob, abs=1e-6)
    assert actual == expected


def test_idle_fill_reports_a_controller_limit_at_placement(monkeypatch):
    from cudaq_pulse._idle_fills import _LaneGapError
    from cudaq_pulse.controller import ControllerLimitError

    from tests.parity.make_idle_active_reset_golden import (
        active_reset,
        host,
        lower_with_idle_diagnostic,
    )

    fixture = Path(__file__).with_name("idle_active_reset.json")
    data = json.loads(fixture.read_bytes())["controller_budget"]["system"]
    # Leave room to measure the fill. Reject the placement after its length is known.
    data["control_system"]["controllers"][0]["max_pulses"] = 100
    system = pulse.QuantumSystem.from_dict(data)
    values = (*system.qudits, 2000, False)
    compiled = pulse.compile(host, quantum_system=system, schedule="asap")
    plain = compiled.lower(*values)
    replacement = compiled.replace_idle(
        pulse.IdleReplacement(active_reset, threshold=100, align="start", qudits=[system.qudits[0]])
    )
    specialize = type(host)._specialize

    def refuse_measured_fill(self, values, target, options):
        if getattr(getattr(options, "_sites", None), "measured", None):
            raise ControllerLimitError(["controllers[0]: pulse budget reached"], system=True)
        return specialize(self, values, target, options)

    monkeypatch.setattr(type(host), "_specialize", refuse_measured_fill)
    program, gap = lower_with_idle_diagnostic(replacement, _LaneGapError, *values)
    (window,) = program.idle_windows
    assert gap.moves
    expected = (
        "left alone: with active_reset() written in, the program does not fit the control system"
    )
    assert gap.reason == window.result == expected
    assert list(program.schedule) == list(plain.schedule)
