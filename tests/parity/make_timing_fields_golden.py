# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record timing fields and the shared scheduled MLIR that produced them."""

import json
from dataclasses import asdict
from pathlib import Path

import cudaq_pulse as pulse


@pulse.classical(link="fb", max_latency_ns=200)
def next_wait(bits: pulse.Bits) -> float:
    return 40.0 if bits[0] else 80.0


@pulse.classical(link="fb", max_latency_ns=200, latency_mode="blocking")
def blocking_choice(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.kernel
def rolled_wait(a, b, trips: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(trips):
        outcome = readout(rb, square(400 * pulse.ns, 0.05))
        delay = next_wait.submit([outcome]).result()
        wait(db, delay * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
        sync(db, rb)
        drive(da, square(20 * pulse.ns, 0.2))


@pulse.kernel
def unbounded_wait(b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    outcome = readout(rb, square(400 * pulse.ns, 0.05))
    delay = next_wait.submit([outcome]).result()
    wait(db, delay * pulse.ns)
    drive(db, square(40 * pulse.ns, 0.2))


@pulse.kernel
def blocking_answer(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    drive(da, square(20 * pulse.ns, 0.2))
    outcome = readout(rb, square(400 * pulse.ns, 0.05))
    flip = blocking_choice.submit([outcome]).result()
    sync(db, rb)
    if flip:
        drive(db, square(40 * pulse.ns, 0.2))
    drive(da, square(20 * pulse.ns, 0.2))


@pulse.kernel
def fixed_loop(a):
    da = get_drive_line(a)
    for _ in range(100):
        pulse.round_period(100)
        drive(da, square(40, 0.1))


@pulse.kernel
def trailing_answer(a):
    ra = get_readout_line(a)
    outcome = readout(ra, square(40, 0.05))
    next_wait.submit([outcome]).result()


def timing_fields(program):
    timing = program.timing
    breaks = []
    for point in timing.breaks:
        row = asdict(point)
        del row["source_file"]
        del row["source_line"]
        breaks.append(row)
    return {
        "exact": timing.exact,
        "lines": timing.lines,
        "ends": timing._ends,
        "moves": timing._moves,
        "breaks": breaks,
        "loops": [
            {
                "trips": loop.trips,
                "period_cycles": loop.period_cycles,
                "held_cycles": loop.held_cycles,
            }
            for loop in timing.loops
        ],
        "reserved": [asdict(answer) for answer in timing.reserved],
    }


def fixture():
    system = pulse.quantum_system("transmon_surface17", layout=[0, 1])
    control = pulse.ControlSystem(links={"fb": pulse.Link(fixed_ns=4, feedback_ns=8)})
    a, b = system.qudits[:2]
    fixtures = {}
    for name, kernel, values in (
        ("rolled wait", rolled_wait, (a, b, 3)),
        ("unbounded wait", unbounded_wait, (b,)),
        ("blocking answer", blocking_answer, (a, b)),
        ("fixed loop", fixed_loop, (a,)),
        ("trailing answer", trailing_answer, (a,)),
    ):
        program = pulse.compile(
            kernel, control_system=control, unroll_threshold=0, quantum_system=system
        ).lower(*values)
        mlir = program.mlir()
        # A report from these bytes keeps the callable names recorded in MLIR.
        program.classical = ()
        fixtures[name] = {
            "mlir": mlir,
            "timing": timing_fields(program),
            "latest_end_cycles": program.timing.latest_end_cycles,
        }
    return fixtures


if __name__ == "__main__":
    Path(__file__).with_name("timing_fields.json").write_text(
        json.dumps(fixture(), indent=2) + "\n", encoding="utf-8"
    )
