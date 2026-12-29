# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python oracle for the shared backend registry diagnostics."""

import json
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import InvalidValueError, Problem, backends
from cudaq_pulse._validation import _emit, _Report

GOLDEN = Path(__file__).with_name("fixtures") / "backend_registry_diagnostics.json"


@pulse.kernel
def probe(qudit):
    drive(get_drive_line(qudit), square(40, 0.1))


class Backend:
    name = "diagnostic_fixture"

    def __init__(self, formats):
        self.formats = formats

    def control_system(self):
        raise AssertionError("lookup should not use the backend")

    def emit(self, program):
        raise AssertionError("lookup should not emit a program")

    def run(self, artifact, *, shots_count=1):
        raise AssertionError("lookup should not run a program")


def _problem(problem):
    if problem is None:
        return None
    result = {
        "message": problem.message,
        "path": problem.path,
        "fix": problem.fix or None,
        "file": problem.file,
        "line": problem.line,
        "column": problem.column,
        "source": problem.source or None,
    }
    if problem.value is not Problem.UNSET:
        result["value"] = problem.value
    return result


def _metadata(error):
    return {
        "problems": [_problem(problem) for problem in error.problems],
        "location": _problem(error.location),
    }


def missing_backends():
    diagnostics = []
    cases = [
        ("lab's Ω\n", ()),
        ("readout_alph", ("readout_beta", "readout_alpha")),
        ("!?", ("readout_beta", "readout_alpha")),
        ("cit", ("cot", "cat")),
        ("無形式_予備", ("無形式", "readout")),
        ("b" + "a" * 210, ("c" + "a" * 210,)),
        ("a" * 200 + "xb", ("a" * 200 + "yb",)),
    ]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(backends, "_entry_points", lambda: {})
        patch.setattr(backends, "_registered", {})
        patch.setattr(backends, "_loaded", {})
        patch.setattr(backends, "_generation", backends._generation)
        for wanted, available in cases:
            for name in available:
                backends.register(name, lambda: Backend(()))
            with pytest.raises(backends.BackendNotFoundError) as caught:
                backends.get(wanted)
            diagnostics.append(
                {"name": wanted, "available": list(available), "message": str(caught.value)}
                | _metadata(caught.value)
            )
            for name in available:
                backends.unregister(name)
    return diagnostics


def supplied_problems():
    problems = (
        Problem("no status returned", "controller.status", None),
        Problem(
            "line is unavailable",
            "program.lines[2]",
            2,
            "choose an active line",
            file="controller.toml",
            line=9,
            column=4,
            source="line = 2",
        ),
        Problem("check the device mapping", file="installation.json"),
    )
    missing = "unknown_controller"
    cases = []
    metadata = _metadata(backends.BackendError(problems=problems))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(backends, "_entry_points", lambda: {})
        patch.setattr(backends, "_registered", {})
        patch.setattr(backends, "_loaded", {})
        patch.setattr(backends, "_generation", backends._generation)
        with pytest.raises(backends.BackendNotFoundError) as absent:
            backends.get(missing)
        for kind, message in (
            (backends.BackendError, "could not configure the controller"),
            (backends.BackendNotFoundError, str(absent.value)),
            (backends.IncompatibleBackendError, "the controller cannot play this program"),
        ):
            raised = kind(message, problems=problems)

            def factory(raised=raised):
                raise raised

            backends.register("annotated", factory)
            with pytest.raises(kind) as caught:
                backends.get("annotated")
            assert caught.value is raised
            assert _metadata(caught.value) == metadata
            cases.append({"kind": kind.__name__, "header": message, "display": str(caught.value)})

    class RefusingBackend(Backend):
        def emit(self, program):
            raise backends.IncompatibleBackendError(cases[-1]["header"], problems=problems)

    system = pulse.quantum_system("transmon_surface17")
    lowered = probe.lower(system.qudits[0])
    report = _Report("fixture")
    program = lowered.export_to_controller(version=1)
    assert not _emit(report, RefusingBackend(()), "annotated", program, lowered, None, 1, 0.0)
    capped = backends.BackendError("too many problems", problems=[problems[0]] * 11)
    return {
        "missing": missing,
        "cases": cases,
        "metadata": metadata,
        "validation_row": list(report.lines[0]),
        "capped": str(capped),
    }


def capture():
    invalid_names = []
    for name in ["", "two words", "lab's Ω", 'lab "A"\n']:
        with pytest.raises(InvalidValueError) as caught:
            backends.register(name, lambda: Backend(()))
        invalid_names.append({"name": name, "message": str(caught.value)})

    diagnostics = []
    for name, formats in [("diagnostic_future", ("cudaq-pulse.controller/3",)), ("無形式", ())]:
        backends.register(name, lambda formats=formats: Backend(formats))
        try:
            with pytest.raises(backends.IncompatibleBackendError) as caught:
                backends.get(name)
            diagnostics.append(
                {"name": name, "formats": list(formats), "message": str(caught.value)}
                | _metadata(caught.value)
            )
        finally:
            backends.unregister(name)
    message = "backend execution failed on a device"
    execution = backends.BackendError(message)
    return {
        "invalid_names": invalid_names,
        "formats": diagnostics,
        "missing": missing_backends(),
        "execution": {"message": message, "display": str(execution)} | _metadata(execution),
        "supplied": supplied_problems(),
    }


def test_backend_registry_diagnostics_match_oracle():
    assert capture() == json.loads(GOLDEN.read_bytes())


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(capture(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
