# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import re
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.controller import ControllerLimitError
from cudaq_pulse.ops import drive, get_drive_line, square

ORACLE = json.loads(
    (Path(__file__).parent / "fixtures" / "backend_instruction_counts.json").read_bytes()
)


class Station:
    name = "station"
    formats = ("cudaq-pulse.controller/1",)

    def __init__(self, instructions, line=None):
        self.instructions = instructions
        self.line = line

    def count_instructions(self, program):
        if self.line is not None:
            return {self.line: self.instructions}
        assert len(program["events"]) == 1
        return {line["line"]: self.instructions for line in program["lines"]}


@pulse.kernel
def one_pulse(qudit):
    drive(get_drive_line(qudit), square(20, 0.2))


def lower(backend):
    system = pulse.quantum_system("transmon_surface17")
    qudit = system.qudits[0]
    controller = pulse.Controller(
        backend=backend, drive_lines=[qudit.index], max_line_instructions={"drive": 7}
    )
    return pulse.compile(one_pulse, quantum_system=system, control_system=controller).lower(qudit)


def test_backend_instruction_counts_oracle():
    lower(Station(7))
    with pytest.raises(ControllerLimitError) as caught:
        lower(Station(8))
    error = caught.value
    assert type(error).__name__ == ORACLE["kind"]
    assert error.code == ORACLE["code"]
    assert str(error) == ORACLE["diagnostic"]

    with pytest.raises(pulse.InvalidValueError, match=re.escape(ORACLE["invalid_line"])):
        lower(Station(8, line=9))
