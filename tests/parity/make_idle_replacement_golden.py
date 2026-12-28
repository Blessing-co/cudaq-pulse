# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python idle replacement schedules and tutorial crosstalk."""

import argparse
import difflib
import json
import math
from dataclasses import replace
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems.base import layout_frequencies
from cudaq_pulse.runtime._attributes import _resonator

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name("idle_replacement.json")


@pulse.kernel
def between_drives(first, second, spectator):
    a, b, c = get_drive_line(first), get_drive_line(second), get_drive_line(spectator)
    drive(a, square(40, 0.1))
    drive(b, square(40, 0.1))
    drive(c, square(40, 0.1))
    sync(a, b, c)
    drive(c, square(160, 0.1))
    sync(a, b, c)
    drive(a, square(40, 0.1))
    drive(b, square(40, 0.1))


@pulse.kernel
def early(qudit, window):
    drive(get_drive_line(qudit), square(40, 0.2))


@pulse.kernel(unroll_threshold=0)
def retained_plain_drives(first, second, trips: int):
    line, other = get_drive_line(first), get_drive_line(second)
    for _ in range(trips):
        drive(line, square(40, 0.1))
        sync(line, other)
        drive(other, square(80, 0.2))
        sync(line, other)
    drive(line, square(40, 0.2))


@pulse.kernel
def late(qudit, window):
    drive(get_drive_line(qudit), square(80, 0.3))


@pulse.kernel
def shared_gap(first, second, spectator, busy_neighbour: bool):
    a, b, c = get_drive_line(first), get_drive_line(second), get_drive_line(spectator)
    drive(a, square(40, 0.1))
    drive(b, square(40, 0.1))
    drive(c, square(40, 0.1))
    sync(a, b, c)
    if busy_neighbour:
        drive(b, square(80, 0.1))
    drive(c, square(160, 0.1))
    sync(a, b, c)
    drive(a, square(40, 0.1))
    drive(b, square(40, 0.1))


@pulse.kernel
def idle_at_syncs(data, other, leading: int, trailing: int):
    a, b = get_drive_line(data), get_drive_line(other)
    if not leading:
        drive(a, square(40, 0.1))
        drive(b, square(40, 0.1))
        sync(a, b)
    drive(b, square(80, 0.1))
    sync(a, b)
    drive(b, square(80, 0.1))
    sync(a, b)
    if not trailing:
        drive(a, square(40, 0.1))


@pulse.kernel
def wait_only(qudit, window):
    wait(get_drive_line(qudit), window)


@pulse.kernel
def two_lines(first, second):
    a, b = get_drive_line(first), get_drive_line(second)
    drive(a, square(40, 0.1))
    drive(b, square(400, 0.1))
    sync(a, b)
    drive(a, square(40, 0.1))


@pulse.kernel
def pi(qudit, window):
    drive(get_drive_line(qudit), gaussian(40, 0.2, 10))


def _drive_lane_system(lanes):
    from cudaq_pulse.controller import DriveLine, ReadoutLine

    from tests._handles import ladder_target

    box = pulse.Controller(
        drive_lines=[DriveLine(q) for q in range(2)],
        readout_lines=[ReadoutLine(q) for q in range(2)],
    )
    return ladder_target(
        2, control_system=pulse.ControlSystem(controllers=[box], max_concurrent_drives=lanes)
    )


def drive_lane_cases():
    from cudaq_pulse._idle import _LaneGapError
    from cudaq_pulse._idle_windows import LANES
    from cudaq_pulse._target import export

    from tests.parity.make_idle_active_reset_golden import lower_with_idle_diagnostic

    cases = []
    for lanes in (1, 2):
        system = _drive_lane_system(lanes)
        compiled = pulse.compile(two_lines, schedule="alap_rcp", quantum_system=system)
        plain = compiled.lower(*system.qudits)
        rule = pulse.IdleReplacement(pi, threshold=100, leading=True)
        replacing = compiled.replace_idle(rule)
        if lanes == 1:
            program, _ = lower_with_idle_diagnostic(replacing, _LaneGapError, *system.qudits)
            (window,) = program.idle_windows
            assert not window.filled
            assert window.result == LANES
        else:
            program = replacing.lower(*system.qudits)
        cases.append(
            {
                "lanes": lanes,
                "target": export(system),
                "windows": [
                    [window.qudit, window.start, window.end, window.filled, window.result]
                    for window in program.idle_windows
                ],
                "plain_pulses": drive_times(plain),
                "pulses": drive_times(program),
                "duration_cycles": round(float(program.duration) * system.clock_ghz),
            }
        )
    return cases


def drive_times(program):
    return sorted(
        (event.qudit, event.start_cycles, event.duration_cycles)
        for event in program.schedule
        if event.kind == "drive"
    )


def retained_idle_fill_cases():
    from cudaq_pulse.controller import _rolled_walk

    system = pulse.quantum_system("transmon_surface17", layout=[0, 1])
    one_lane = _drive_lane_system(1)

    def loop_and_drives(schedule):
        lines, events, _ = _rolled_walk(schedule)
        (loop,) = [event for event in events if event["kind"] == "loop"]
        drives = [
            [lines[event["line"]]["qudit"], event["start_cycles"], event["duration_cycles"]]
            for event in loop["body"]
            if event["kind"] == "play"
        ]
        return loop["trips"], loop["period_cycles"], drives

    results = []
    for schedule, trips, target, fill in (
        ("asap", 3, system, early),
        ("asap", 1_000, system, early),
        ("asap", 1_000_000_000, system, early),
        ("rcp", 1_000, system, early),
        ("alap_rcp", 1_000, system, early),
        ("rcp", 1_000, one_lane, wait_only),
        ("alap_rcp", 1_000, one_lane, wait_only),
    ):
        first, second = target.qudits
        rule = pulse.IdleReplacement(fill, threshold=80, qudits=[first], align="center")
        compiled = pulse.compile(retained_plain_drives, schedule=schedule, quantum_system=target)
        filled = compiled.replace_idle(rule)
        plain = compiled.lower(first, second, trips)
        program = filled.lower(first, second, trips)
        (window,) = program.idle_windows
        plain_trips, period, plain_drives = loop_and_drives(plain)
        filled_trips, filled_period, filled_drives = loop_and_drives(program)
        assert plain_trips == filled_trips == trips
        assert period == filled_period
        assert plain.duration == program.duration
        results.append(
            {
                "trips": trips,
                "period": period,
                "window": [window.qudit, window.start, window.end, window.rounds, window.result],
                "plain_drives": plain_drives,
                "filled_drives": filled_drives,
                "duration_cycles": round(float(program.duration) * target.clock_ghz),
            }
        )
        if schedule != "asap":
            results[-1]["schedule"] = schedule
        if fill is wait_only:
            results[-1]["wait_only"] = True
    return results


def rule_batches(system):
    first, second, spectator = (system.qudits[index] for index in range(3))
    compiled = pulse.compile(between_drives, quantum_system=system)
    batches = []
    for second_threshold in (160, 161):
        program = compiled.replace_idle(
            pulse.IdleReplacement(late, threshold=second_threshold, qudits=[second], align="end"),
            pulse.IdleReplacement(early, threshold=160, qudits=[first], align="start"),
        ).lower(first, second, spectator)
        batches.append(
            {
                "second_threshold": second_threshold,
                "windows": [
                    [window.qudit, window.start, window.end, window.filled]
                    for window in program.idle_windows
                ],
                "pulses": drive_times(program),
                "duration_cycles": round(float(program.duration) * system.clock_ghz),
            }
        )
    return batches


def shared_gap_cases(system):
    first, second, spectator = (system.qudits[index] for index in range(3))

    @pulse.kernel
    def hold(carrier, window):
        drive(get_drive_line(carrier), square(window, 0.05))
        drive(get_drive_line(second), square(window, 0.2))

    compiled = pulse.compile(shared_gap, quantum_system=system)
    cases = []
    anchor = pulse.IdleReplacement(hold, threshold=160, qudits=[first])
    neighbour = pulse.IdleReplacement(late, threshold=160, qudits=[second])
    for busy, competing in ((False, False), (True, False), (False, True)):
        rules = (anchor, neighbour) if competing else (anchor,)
        program = compiled.replace_idle(*rules).lower(first, second, spectator, busy)
        cases.append(
            {
                "busy_neighbour": busy,
                "competing_fill": competing,
                "windows": [
                    [window.qudit, window.start, window.end, window.filled, window.result]
                    for window in program.idle_windows
                ],
                "pulses": drive_times(program),
                "duration_cycles": round(float(program.duration) * system.clock_ghz),
            }
        )
    return cases


def sync_cases(system):
    first, second = system.qudits[0], system.qudits[1]
    compiled = pulse.compile(idle_at_syncs, quantum_system=system)
    fills = {"drive": early, "none": None, "wait": wait_only}
    cases = []
    for edge, fill, threshold, enabled in (
        ("interior", "drive", 80, False),
        ("interior", "drive", 81, False),
        ("interior", "none", 80, False),
        ("interior", "wait", 80, False),
        ("leading", "drive", 80, False),
        ("leading", "drive", 80, True),
        ("trailing", "drive", 80, False),
        ("trailing", "drive", 80, True),
    ):
        leading, trailing = edge == "leading", edge == "trailing"
        program = compiled.replace_idle(
            pulse.IdleReplacement(
                fills[fill],
                threshold=threshold,
                qudits=[first],
                leading=enabled and leading,
                trailing=enabled and trailing,
            )
        ).lower(first, second, int(leading), int(trailing))
        cases.append(
            {
                "edge": edge,
                "fill": fill,
                "threshold": threshold,
                "enabled": enabled,
                "windows": [
                    [window.start, window.end, window.result] for window in program.idle_windows
                ],
                "display": [window_display(window) for window in program.idle_windows],
                "pulses": drive_times(program),
            }
        )
    return cases


def window_display(window):
    # The Rust twin uses compile() without retaining source locations.
    before = window.before
    if before is not None:
        before = before.partition(" at line ")[0]
    return str(replace(window, before=before))


def fixture():
    path = ROOT / "docs/tutorials/scripts/idle_replacement.py"
    source = path.read_text()
    scope = {"__file__": str(path), "__name__": "idle_replacement"}
    exec(compile(source.split('print(f"no fill:', 1)[0], str(path), "exec"), scope)
    fills = source.split("# %% Filling it with echoes\n", 1)[1]
    exec(compile(fills.split("for count in (1, 2, 4):", 1)[0], str(path), "exec"), scope)
    system = scope["system"]
    d5, z2 = scope["d5"], scope["z2"]
    carriers = (d5.index, z2.index)
    active = set(carriers)
    frequencies = layout_frequencies(system._description, carriers)
    counts = []
    for count in (0, 1, 2, 4):
        fill = scope["evenly_spaced"](count) if count else None
        rule = pulse.IdleReplacement(fill, threshold=160 * pulse.ns, qudits=[d5])
        compiled = scope["compiled"].replace_idle(rule)
        cases = []
        for flip in (0, 1):
            for quarter in (0, 1):
                program = compiled.lower(d5, z2, flip, quarter)
                result = pulse.simulate(program, dt_ns=0.02, levels=2)
                cases.append(
                    {
                        "flip": flip,
                        "quarter": quarter,
                        "excited": result.level_populations(d5)[1],
                        "windows": [
                            [window.qudit, window.start, window.end, window.filled]
                            for window in program.idle_windows
                        ],
                        "pulses": [
                            [event.kind, event.qudit, event.start_cycles, event.duration_cycles]
                            for event in program.schedule
                            if event.kind in ("drive", "readout")
                        ],
                    }
                )
        populations = [case["excited"] for case in cases]
        phase = [
            math.atan2(2 * sine - 1, 2 * cosine - 1)
            for cosine, sine in (populations[:2], populations[2:])
        ]
        counts.append(
            {
                "count": count,
                "cases": cases,
                "phase_degrees": math.degrees(math.remainder(phase[1] - phase[0], math.tau)),
            }
        )
    return {
        "carriers": carriers,
        "flip_cycles": scope["flip_cycles"],
        "frequency_hz": [frequencies.get(q, system.physical_qudits[q]._frame_hz) for q in carriers],
        "drive_scale": [system.drive_amplitude_scale(q) for q in carriers],
        "t1_ns": [system.physical_qudits[q].t1_us * 1000 for q in carriers],
        "t2_ns": [system.physical_qudits[q].t2_star_us * 1000 for q in carriers],
        "thermal": [system.physical_qudits[q].thermal_population for q in carriers],
        "couplings": [
            {"carriers": coupling.qudits, "strength_hz": coupling.strength_hz}
            for coupling in system.couplings
            if active.issuperset(coupling.qudits)
        ],
        "static_zz": [
            {"carriers": term.qudits, "rate_hz": term.rate_hz}
            for term in system.residual_zz
            if active.issuperset(term.qudits)
        ],
        "resonator": _resonator(system._description, z2.index),
        "chi_hz": system.readout_crosstalk[0].chi_hz,
        "counts": counts,
        "rule_batches": rule_batches(system),
        "shared_gap_cases": shared_gap_cases(system),
        "sync_cases": sync_cases(system),
        "drive_lane_cases": drive_lane_cases(),
        "retained_idle_fill_cases": retained_idle_fill_cases(),
    }


def check_reference(actual, expected):
    """Check exact authored data and schedules, allowing computed roundoff."""
    for observed, recorded in zip(actual["frequency_hz"], expected["frequency_hz"], strict=True):
        if not math.isclose(observed, recorded, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"carrier frequency {observed} differs from {recorded}")
    del actual["frequency_hz"], expected["frequency_hz"]
    observed = actual["resonator"].pop()
    recorded = expected["resonator"].pop()
    if not math.isclose(observed, recorded, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"readout photon number {observed} differs from {recorded}")
    for got, want in zip(actual["counts"], expected["counts"], strict=True):
        phase, reference = got.pop("phase_degrees"), want.pop("phase_degrees")
        if not math.isclose(phase, reference, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError(f"idle replacement phase {phase} differs from {reference}")
        for case, saved in zip(got["cases"], want["cases"], strict=True):
            population, reference = case.pop("excited"), saved.pop("excited")
            if not math.isclose(population, reference, rel_tol=0.0, abs_tol=1e-10):
                raise ValueError(f"excited population {population} differs from {reference}")
    observed = json.dumps(actual, sort_keys=True, indent=2)
    recorded = json.dumps(expected, sort_keys=True, indent=2)
    if observed != recorded:
        diff = difflib.unified_diff(
            recorded.splitlines(), observed.splitlines(), fromfile=GOLDEN.name, tofile="Python"
        )
        raise ValueError("\n".join(diff))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if args.check:
        try:
            check_reference(json.loads(output), json.loads(GOLDEN.read_bytes()))
        except ValueError as error:
            raise SystemExit(str(error)) from error
    else:
        GOLDEN.write_text(output)
