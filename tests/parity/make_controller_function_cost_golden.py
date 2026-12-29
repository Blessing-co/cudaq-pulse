# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python's static resource summary and processor cost evaluation."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import cudaq_pulse as pulse
from cudaq_pulse._op_tables import _COUNTED
from cudaq_pulse._target import export
from cudaq_pulse.controller import ControllerLimitError, OpClass, OpCycles
from cudaq_pulse.controller import usage as controller_usage


def double(value):
    return 2 * value


@pulse.classical(max_latency_ns=240, link="controller")
def accumulate(value: int) -> int:
    total = value
    for _ in range(5):
        total += value
    if total > 10:
        total = double(total)
    else:
        total -= 1
    return total


@pulse.classical(max_latency_ns=240, link="controller")
def dynamic(value: int) -> int:
    while value > 0:
        value -= 1
    while value < -1:
        value += 1
    while value > 1:
        value -= 1
    while value < -2:
        value += 1
    while value > 2:
        value -= 1
    while value < -3:
        value += 1
    return value


@pulse.classical(max_latency_ns=100, link="controller")
def estimate(value: int) -> int:
    for _ in range(5):
        value += 1
    return value


@pulse.classical(max_latency_ns=85, link=9)
def has_signal(value: int) -> bool:
    return value > 7


def declare_source_only(function):
    function.__name__ = function.__qualname__ = "source_only"
    function.__annotations__ = {"value": int, "return": int}
    return pulse.classical(max_latency_ns=100, link="controller")(function)


source_only = declare_source_only(lambda value: value + 1)


@pulse.kernel
def source_only_call(q):
    source_only.submit(1).result()
    drive(get_drive_line(q), square(20, 0.1))


@pulse.kernel
def two_calls(q):
    first = accumulate.submit(5)
    second = accumulate.submit(6)
    first.result()
    second.result()
    drive(get_drive_line(q), square(20, 0.1))


@pulse.kernel
def mixed_calls(q):
    first = accumulate.submit(5)
    second = dynamic.submit(6)
    first.result()
    second.result()
    drive(get_drive_line(q), square(20, 0.1))


@pulse.kernel
def checked_calls(q):
    first = estimate.submit(5)
    second = estimate.submit(6)
    first.result()
    second.result()
    drive(get_drive_line(q), square(20, 0.1))


def profile(cost):
    return {
        "name": cost.name,
        "ops": {operation: cost.ops[operation] for operation in _COUNTED},
        "size": cost.size,
        "local_count": cost.local_count,
        "loop_count": cost.loop_count,
        "helpers": cost.helpers,
        "violations": cost.violations,
        "iteration_count": cost.iteration_count,
        "unrolled_size": cost.unrolled_size,
        "uses": {operation.value: source for operation, source in cost.uses.items()},
        "total": cost.total,
        "runs_on_processor": cost.runs_on_processor,
    }


def standalone_usage(usage):
    return {
        key: getattr(usage, key)
        for key in (
            "function",
            "link",
            "op_count",
            "unrolled",
            "state_bytes",
            "request_bytes",
            "answer_bytes",
            "compute_cycles",
            "compute_ns",
            "max_latency_ns",
            "calls_per_shot",
            "slack_ns",
        )
    }


def feasibility_cases(system):
    cases = {}
    unsupported = ["loop", "mul", "compare"]
    options = {
        "all operations": ([], False),
        "unsupported operations": (unsupported, False),
        "unsupported operations and variable cost": (unsupported, True),
    }
    for name, (classes, fixed) in options.items():
        processor = pulse.Processor(
            unsupported=classes, fixed_cost_only=fixed, max_concurrent_calls=2
        )
        control = pulse.ControlSystem(
            controllers=[pulse.Controller(processors=[processor], model="FeasibilityBoard")],
            links={"controller": pulse.Link()},
        )
        compiled = pulse.compile(mixed_calls, quantum_system=system, control_system=control)
        try:
            report = compiled.lower(system.qudits[0]).controller_usage
        except ControllerLimitError as error:
            report = error.usage
        assert not report.exceeded
        cases[name] = {
            "control_system": export(system, control)["control_system"],
            "unsupported": [kind.value for kind in processor.unsupported],
            "loops": processor.loops,
            "fixed_cost_only": processor.fixed_cost_only,
            "violations": report.violations,
        }
    return cases


def mixed_report(system):
    open_link = pulse.Link(slots=2, slot_bytes=32)
    loose = pulse.ControlSystem(
        controllers=[pulse.Controller(processors=[pulse.Processor(max_concurrent_calls=2)])],
        links={"controller": open_link},
    )
    lowered = pulse.compile(mixed_calls, quantum_system=system, control_system=loose).lower(
        system.qudits[0]
    )
    processor = pulse.Processor(
        clock_ghz=0.05,
        cycles_per_op=OpCycles(add=2, branch=4),
        unsupported=["loop", "mul", "compare"],
        fixed_cost_only=True,
        max_ops_per_function=7,
        max_ops_total=9,
        max_state_bytes_per_function=35,
        max_state_bytes_total=39,
        max_calls_per_shot=1,
        max_bytes_per_shot=127,
    )
    controllers = [pulse.Controller(model="MixedBoard", processors=[processor])]
    tight_link = pulse.Link(slots=1, slot_bytes=31)
    tight = pulse.ControlSystem(controllers=controllers, links={"controller": tight_link})
    calls = lowered.classical_report()
    # Apply the tighter bounds to the same schedule so all violations are visible together.
    snapshot = SimpleNamespace(
        options=replace(lowered.options, machine=tight._machine),
        classical=lowered.classical,
        scheduled=True,
        quantum_system=system,
        classical_report=lambda: calls,
    )
    report = controller_usage(snapshot)
    target = pulse.ControlSystem(controllers=controllers, links={"controller": open_link})
    off_board = pulse.ControlSystem(links={"controller": open_link})
    off_board_report = controller_usage(
        SimpleNamespace(
            options=replace(lowered.options, machine=off_board._machine),
            classical=lowered.classical,
            scheduled=True,
            quantum_system=system,
            classical_report=lambda: calls,
        )
    )
    return {
        "control_system": export(system, target)["control_system"],
        "display": str(report),
        "usage_records": usage_records(report),
        "controllers": [
            [row.controller, row.model, [processor.index for processor in row.processors]]
            for row in report.controllers
        ],
        "without_processors": {
            "control_system": export(system, off_board)["control_system"],
            "off_board": off_board_report.off_board,
            "display": str(off_board_report),
        },
        "slots": tight_link.slots,
        "slot_bytes": tight_link.slot_bytes,
        "violations": report.violations,
        "exceeded": [asdict(limit) | {"over": limit.over} for limit in report.exceeded],
    }


def usage_records(report):
    controllers = []
    for controller in report.controllers:
        processors = []
        for row in controller.processors:
            functions = []
            for function in row.functions:
                # Rust's cost record iterates its source map in operation-class order.
                sites = function.cost._used
                ordered = {str(kind): sites[str(kind)] for kind in OpClass if str(kind) in sites}
                functions.append(replace(function, cost=replace(function.cost, _used=ordered)))
            processors.append(replace(row, functions=tuple(functions)))
        controllers.append(
            {
                "display": repr(replace(controller, processors=tuple(processors))),
                "processors": [
                    {"display": repr(row), "configuration": row.processor.as_dict()}
                    for row in processors
                ],
            }
        )
    return controllers


def checked_lowering(system):
    cases = {}
    for name, table, limits in (
        ("accepted", OpCycles(), {"max_concurrent_calls": 2}),
        (
            "rejected",
            OpCycles(add=2, loop=9),
            {"max_calls_per_shot": 1, "max_bytes_per_shot": 127, "max_concurrent_calls": 1},
        ),
    ):
        processor = pulse.Processor(clock_ghz=0.25, cycles_per_op=table, **limits)
        control = pulse.ControlSystem(
            controllers=[pulse.Controller(processors=[processor], model="CheckedBoard")],
            links={"controller": pulse.Link()},
        )
        compiled = pulse.compile(checked_calls, quantum_system=system, control_system=control)
        diagnostic = None
        try:
            report = compiled.lower(system.qudits[0]).controller_usage
        except ControllerLimitError as error:
            assert name == "rejected"
            report = error.usage
            assert tuple(error.violations) == report.violations
            diagnostic = {
                "kind": type(error).__name__,
                "code": error.code,
                "exact_message": str(error),
                "location": None if error.location is None else str(error.location),
                "problems": [str(problem) for problem in error.problems],
                "exceeded": list(error.exceeded),
            }
        else:
            assert name == "accepted"
        cost = processor.usage(estimate)
        cases[name] = {
            "control_system": export(system, control)["control_system"],
            "violations": report.violations,
            "exceeded": [asdict(limit) | {"over": limit.over} for limit in report.exceeded],
            "compute_cycles": cost.compute_cycles,
            "compute_ns": cost.compute_ns,
            "slack_ns": cost.slack_ns,
            "op_count": cost.op_count,
            "state_bytes": cost.state_bytes,
            "processor_configuration": report.controllers[0].processors[0].processor.as_dict(),
        }
        if diagnostic is not None:
            cases[name]["diagnostic"] = diagnostic
    return cases


def standalone_report():
    from cudaq_pulse.controller import (
        ControllerUsage,
        LimitExceeded,
        LinkUsage,
        ProcessorUsage,
        UsageReport,
    )

    processor = ProcessorUsage(
        controller=0,
        index=0,
        processor=pulse.Processor(clock_ghz=0.25, max_concurrent_calls=2),
        clock_ghz=0.25,
        functions=(),
        op_count=0,
        state_bytes=0,
        calls_per_shot=0,
        bytes_per_shot=0,
        peak_concurrent_calls=0,
    )
    report = UsageReport(
        controllers=(ControllerUsage(0, "MeasuredBoard", (processor,)),),
        off_board=("archive_trace", "send_metrics"),
        violations=("link 'telemetry' holds 4 requests at once; it has 2 slots: 2 requests over",),
        exceeded=(LimitExceeded("link 'telemetry'", "slots", 4, 2, "requests"),),
        links=(LinkUsage("telemetry", 6, 4, 2, 48, 64, 256),),
    )
    without_text = replace(report, violations=())
    return {
        "empty_display": str(UsageReport(controllers=(), off_board=(), violations=())),
        "display": str(report),
        "within_limits": report.within_limits,
        "exceeded": [asdict(limit) | {"over": limit.over} for limit in report.exceeded],
        "without_text": {
            "display": str(without_text),
            "within_limits": without_text.within_limits,
        },
    }


def source_only_lowering(system):
    board = pulse.Controller(processors=[pulse.Processor(fixed_cost_only=True)], model="CostBoard")
    link = pulse.Link()
    strict = pulse.ControlSystem(controllers=[board], links={"controller": link})
    relaxed = pulse.ControlSystem(
        controllers=[pulse.Controller(processors=[pulse.Processor()], model="CostBoard")],
        links={"controller": link},
    )
    qudit = system.qudits[0]
    accepted = pulse.compile(source_only_call, quantum_system=system, control_system=relaxed).lower(
        qudit
    )
    compiled = pulse.compile(source_only_call, quantum_system=system, control_system=strict)
    try:
        compiled.lower(qudit)
    except ControllerLimitError as error:
        return {
            "control_system": export(system, strict)["control_system"],
            "profile": profile(board.processors[0].usage(source_only).cost),
            "accepted_violations": accepted.controller_usage.violations,
            "code": error.code,
            "exact_message": str(error),
            "violations": error.violations,
        }
    raise AssertionError("the fixed-cost processor should reject unreadable callable source")


def fixture():
    system = pulse.quantum_system("transmon_surface17")
    cases = {}
    for mode, loops in (("rolled", True), ("unrolled", False)):
        table = OpCycles(add=2, mul=7, branch=4, compare=3, loop=9 if loops else 1)
        processor = pulse.Processor(
            clock_ghz=0.25,
            cycles_per_op=table,
            unsupported=() if loops else ("loop",),
            max_ops_per_function=7,
            max_ops_total=9,
            max_state_bytes_per_function=35,
            max_state_bytes_total=39,
            max_calls_per_shot=1,
            max_bytes_per_shot=127,
        )
        control = pulse.ControlSystem(
            controllers=[pulse.Controller(processors=[processor], model="StaticBoard")],
            links={"controller": pulse.Link()},
        )
        usage = processor.usage(accumulate)
        compiled = pulse.compile(two_calls, quantum_system=system, control_system=control)
        try:
            compiled.lower(system.qudits[0])
        except ControllerLimitError as error:
            report = error.usage
        else:
            raise AssertionError("static processor budgets should be exceeded")
        processor_usage = report.controllers[0].processors[0]
        exceeded = [asdict(limit) | {"over": limit.over} for limit in report.exceeded]
        traffic = {"max_calls_per_shot", "max_bytes_per_shot", "max_concurrent_calls"}
        cases[mode] = {
            "profile": profile(usage.cost),
            "control_system": export(system, control)["control_system"],
            "static_limits": {
                key: getattr(processor, key)
                for key in (
                    "max_ops_per_function",
                    "max_ops_total",
                    "max_state_bytes_per_function",
                    "max_state_bytes_total",
                )
            },
            "total_cost": {
                "op_count": processor_usage.op_count,
                "state_bytes": processor_usage.state_bytes,
            },
            "exceeded": exceeded,
            "static_exceeded": [limit for limit in exceeded if limit["limit"] not in traffic],
            "cost": standalone_usage(usage),
        }
    processor = pulse.Processor(links=(9,))
    usage = processor.usage(has_signal)
    return {
        "cases": cases,
        "standalone_without_clock": {
            "processor": processor.as_dict(),
            "profile": profile(usage.cost),
            "cost": standalone_usage(usage),
        },
        "dynamic_profile": profile(pulse.Processor().usage(dynamic).cost),
        "feasibility": feasibility_cases(system),
        "mixed_report": mixed_report(system),
        "checked_lowering": checked_lowering(system),
        "standalone_report": standalone_report(),
        "source_only_lowering": source_only_lowering(system),
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="verify the fixture without writing it"
    )
    args = parser.parse_args()
    path = Path(__file__).with_name("controller_function_cost.json")
    contents = json.dumps(fixture(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.check:
        if contents != path.read_text(encoding="utf-8"):
            raise SystemExit(f"{path.name} differs from the Python controller function cost oracle")
        return
    path.write_text(contents, encoding="utf-8")


if __name__ == "__main__":
    main()
