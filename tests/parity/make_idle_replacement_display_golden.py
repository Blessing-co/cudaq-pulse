# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture how Python displays ordinary and staggered idle rules."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, square

GOLDEN = Path(__file__).with_name("idle_replacement_display.json")


@pulse.kernel
def hold(carrier, window):
    drive(get_drive_line(carrier), square(window, 0.1))


@pulse.kernel
def staggered_hold(carrier, window, colour):
    drive(get_drive_line(carrier), square(window, 0.1 * (colour + 1)))


def fixture():
    system = pulse.quantum_system("transmon_lattice:3")
    carriers = system.qudits
    return {
        "list": str(pulse.IdleReplacement(None, threshold=64)),
        "empty_leading": str(pulse.IdleReplacement(None, threshold=8, leading=True)),
        "named": str(
            pulse.IdleReplacement(
                hold, threshold=16, qudits=[carriers[2]], leading=True, trailing=True, align="end"
            )
        ),
        "time_threshold": str(
            pulse.IdleReplacement(
                hold, threshold=1250 * pulse.ns, qudits=[carriers[2], carriers[0]], align="start"
            )
        ),
        "staggered": str(pulse.IdleReplacement(staggered_hold, threshold=6, stagger=True)),
        "groups": str(
            pulse.IdleReplacement(
                staggered_hold,
                threshold=8,
                qudits=carriers,
                trailing=True,
                stagger=[[carriers[0], carriers[2]], [carriers[1]]],
            )
        ),
    }


if __name__ == "__main__":
    from tests.parity.make_idle_replacement_display_golden import fixture as canonical_fixture

    GOLDEN.write_text(
        json.dumps(canonical_fixture(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
