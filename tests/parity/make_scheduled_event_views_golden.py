# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python schedule fields and resolved pulse envelopes together."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.compiler import ScheduledEvent
from cudaq_pulse.controller import sample_waveform


@pulse.kernel
def timeline(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(12):
        drive(d, square(8, 0.3))
        shift_phase(d.tone, 0.125)
    sync(d, r)
    readout(r, square(16, 0.05))


def event_fields(event):
    return {
        "kind": event.kind,
        "line": event.line,
        "qudit": event.qudit,
        "start_cycles": event.start_cycles,
        "duration_cycles": event.duration_cycles,
        "start": event.start if event.start_cycles is not None else None,
        "end": event.end if event.duration_cycles is not None else None,
        "link": event.link,
    }


def fixture():
    system = pulse.quantum_system("transmon_surface17")
    program = pulse.compile(timeline, quantum_system=system, schedule="asap").lower(
        system.qudits[0]
    )
    pulses = []
    for event in program.detail().events:
        if not isinstance(event, pulse.compiler.Pulse):
            continue
        samples = sample_waveform(event.waveform, event.duration_cycles)
        pulses.append(
            {
                "qudit": event.qudit,
                "iteration": event.iteration,
                "frequency_hz": event.frequency_hz,
                "phase_rad": event.phase_rad,
                "sample_count": len(samples),
                "first_sample": [float(samples[0].real), float(samples[0].imag)],
                "last_sample": [float(samples[-1].real), float(samples[-1].imag)],
            }
        )
    return {
        "schedule": [event_fields(event) for event in program.schedule],
        "pulses": pulses,
        "synthetic": [
            event_fields(ScheduledEvent("submit", 3, -1, 20, 4)),
            event_fields(ScheduledEvent("answer", 3, -1, 24, 0)),
            event_fields(ScheduledEvent("wait", 5, 2, None, None)),
        ],
    }


if __name__ == "__main__":
    Path(__file__).with_name("scheduled_event_views.json").write_text(
        json.dumps(fixture(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
