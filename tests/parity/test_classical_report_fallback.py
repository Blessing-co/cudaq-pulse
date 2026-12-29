# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square


@pulse.classical(max_latency_ns=200)
def decide(values: pulse.Bits) -> float:
    return float(values[0])


@pulse.kernel
def feedback(q: pulse.Qudit):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(40, 0.1))
    drive(d, square(40, decide.submit([m]).result()))
    for _ in range(4):
        drive(d, square(40, 0.1))


def test_classical_report_uses_flat_events_for_a_missing_shift():
    target = pulse.quantum_system("transmon_surface17")
    program = pulse.compile(feedback, schedule="asap", unroll_threshold=0).lower(target.qudits[0])
    expected = json.loads(
        (Path(__file__).parent / "fixtures" / "classical_report_fallback.json").read_text(
            encoding="utf-8"
        )
    )
    reference = program.classical_report()
    (call,) = reference
    row = asdict(call)
    row["function"] = row.pop("compiled_name")
    row["iteration"] = list(row["iteration"])
    assert row == expected

    module = program._concrete() if program.rescheduled or program.carriers else program._module
    module_type = type(module)
    call_events = module_type.call_events
    events = module_type.events
    walks = []

    def unshifted(self, _listed, _per_call):
        (nodes,) = call_events(self, 0, 0)
        for index, node in enumerate(nodes):
            if len(node) == 2:
                trips, body = node
                (event,) = body
                assert event[0] == "drive" and event[-1] == [40]
                # The event ABI admits missing shifts. Today's native timed
                # walker emits a numeric shift whenever the start is known.
                nodes[index] = (trips, [(*event[:-1], [None])])
                walks.append("unshifted")
                break
        return (nodes,)

    def flat(self):
        walks.append("flat")
        return events(self)

    with (
        patch.object(module_type, "call_events", unshifted),
        patch.object(module_type, "events", flat),
    ):
        assert program.classical_report() == reference
    assert walks == ["unshifted", "flat"]
