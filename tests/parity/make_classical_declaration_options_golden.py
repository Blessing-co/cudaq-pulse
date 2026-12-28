# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture classical declaration metadata and call manifests."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.classical import ClassicalFunction, emulation, external, function, random_index
from cudaq_pulse.ops import drive, get_drive_line, square


def identity(value: float) -> float:
    return value


def lowered_for(function, system):
    @pulse.kernel
    def scheduled(q):
        function.submit(0.25)
        drive(get_drive_line(q), square(20, 0.25))

    return pulse.compile(scheduled, quantum_system=system).lower(system.qudits[0])


def random_index_manifest(system, options):
    source = random_index(4, **options)

    @pulse.kernel
    def scheduled(q):
        source.submit()
        drive(get_drive_line(q), square(20, 0.25))

    lowered = pulse.compile(scheduled, quantum_system=system).lower(system.qudits[0])
    return emulation.manifest(lowered)


def public_declaration_case(system):
    host_options = {
        "name": "local_step",
        "link": "control",
        "max_latency_ns": 12.0,
        "min_latency_ns": 3.0,
        "nominal_latency_ns": 7.0,
    }
    external_options = {"name": "external_step", "link": "random", "max_latency_ns": 8.0}
    argument = 1.25
    invocations = []

    def reference_step(value: float) -> float:
        invocations.append(value)
        return value + 0.5

    def external_schema(value: float) -> float:
        return float()

    def handler(value: float) -> float:
        return 2 * value

    snapshots = []
    for declare, declare_external in (
        (function, external),
        (pulse.classical, pulse.classical.external),
        (pulse.classical.function, pulse.classical.external),
        (ClassicalFunction, external),
    ):
        invocations.clear()
        local = declare(reference_step, **host_options)
        remote = declare_external(**external_options)(external_schema)

        @pulse.kernel
        def scheduled(q):
            # This kernel is compiled in the same iteration as its declarations.
            value = local.submit(argument).result()  # noqa: B023
            remote.submit(value).result()  # noqa: B023
            drive(get_drive_line(q), square(20, 0.25))

        answer = local.submit(argument)
        assert local.implementation is reference_step and answer.done()
        assert answer.result(timeout=1.0) == (True, answer.result())
        assert invocations == [argument]
        assert remote.implementation is None
        lowered = pulse.compile(scheduled, quantum_system=system).lower(system.qudits[0])
        result = pulse.simulate(lowered, backend="cpu", levels=2, handlers={remote.name: handler})
        assert invocations == [argument, argument]
        (branch,) = result.branches
        try:
            pulse.simulate(lowered, backend="cpu", levels=2)
        except pulse.NotFoundError as error:
            assert remote.name in str(error) and "has no handler" in str(error)
        else:
            raise AssertionError("an external CPU call accepted a missing handler")
        snapshots.append(
            {
                "manifest": emulation.manifest(lowered),
                "host_answer": answer.result(),
                "calls": [
                    {"name": call.compiled_name, "input": call.inputs[0], "answer": call.answer}
                    for call in branch.calls
                ],
            }
        )
    first, *others = snapshots
    assert all(other == first for other in others)
    return {
        "host_options": host_options,
        "external_options": external_options,
        "argument": argument,
        **first,
    }


def fixture():
    source = {
        "name": "classical declaration options",
        "qudits": [
            {
                "index": 0,
                "frequency_hz": 5e9,
                "anharmonicity_hz": -2e8,
                "t1_us": 0,
                "t2_star_us": 0,
            }
        ],
        "control_system": {
            "controllers": [{"drive_lines": [0], "readout_lines": [0]}],
            "links": {
                "control": {"fixed_ns": 5.0, "slot_bytes": 128, "slots": 3},
                "random": {"slot_bytes": 64, "slots": 2},
            },
        },
    }
    system = pulse.QuantumSystem.from_dict(source)
    cases = []
    for mode, timeout, submit in (
        ("bounded", None, "lazy"),
        ("timeout", 17.0, "eager"),
        ("blocking", None, "eager"),
    ):
        function = ClassicalFunction(
            identity,
            name=f"{mode}_choice",
            min_latency_ns=3.0,
            nominal_latency_ns=5.0,
            max_latency_ns=10.0,
            latency_mode=mode,
            timeout_ns=timeout,
            submit=submit,
            deadline_ns=25.0,
            reaction_deadline_ns=30.0,
            link="control",
        )

        lowered = lowered_for(function, system)
        cases.append(
            {
                "mode": mode,
                "manifest": emulation.manifest(lowered),
                "callable": next(
                    line.strip()
                    for line in lowered.mlir().splitlines()
                    if "classical.callable" in line
                ),
            }
        )
    options = {"name": "gate_index", "max_latency_ns": 20.0, "link": "random"}
    return {
        "system": source,
        "cases": cases,
        "random_index": {"options": options, "manifest": random_index_manifest(system, options)},
        "public_declarations": public_declaration_case(system),
    }


if __name__ == "__main__":
    Path(__file__).with_name("classical_declaration_options.json").write_text(
        json.dumps(fixture(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
