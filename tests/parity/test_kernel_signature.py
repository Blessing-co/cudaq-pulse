# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the named arguments and carrier slots shared with the Rust kernel fixture."""

import inspect
import json
from pathlib import Path

import cudaq_pulse as pulse
import pytest

from tests._handles import Q


@pulse.kernel
def displayed():
    drive(get_drive_line(Q[0]), square(40, 0.25))


def test_recorded_and_compiled_kernel_display():
    expected = json.loads(Path(__file__).with_name("kernel_signature.json").read_bytes())[
        "displayed"
    ]
    assert repr(displayed) == expected["kernel_display"]
    assert repr(pulse.compile(displayed)) == expected["compiled_display"]


@pulse.kernel
def fixed(q, amplitude: float, duration: int):
    drive(get_drive_line(q), square(duration, amplitude))


@pulse.kernel
def placed(carrier: pulse.Qudit, amplitude: float, duration: int):
    drive(get_drive_line(carrier), square(duration, amplitude))


@pulse.kernel
def declared(
    amplitude: float, carrier: pulse.Qudit, duration: int, register: pulse.Register, offset: float
):
    drive(get_drive_line(carrier), square(duration, amplitude))
    drive(get_drive_line(register[0]), square(duration, offset))
    drive(get_drive_line(register[1]), square(duration, offset))


@pulse.kernel
def float_array(first: float, carrier: pulse.Qudit, middle: list[float], width: int, last: float):
    line = get_drive_line(carrier)
    for amplitude in (first, *middle, last):
        drive(line, square(width, amplitude))


@pytest.mark.parametrize(
    "name,recorded",
    [("fixed", fixed), ("placed", placed), ("declared", declared), ("float_array", float_array)],
)
def test_kernel_signature(name, recorded):
    reference = json.loads(Path(__file__).with_name("kernel_signature.json").read_bytes())[name]
    annotations = inspect.signature(recorded).parameters
    assert list(recorded.static_parameters) == reference["static"]
    assert list(recorded.runtime_parameters) == reference["runtime"]
    assert [
        name
        for name in recorded.runtime_parameters
        if annotations[name].annotation in (pulse.Qudit, pulse.Register)
    ] == reference["runtime_carriers"]


def test_declared_arguments_lower_with_carriers_and_numeric_values():
    program = declared.lower(0.125, Q[0], 40, Q[1:3], 0.25)
    assert program.carriers == (0, 1, 2)
    assert program.generic.parameters == ("amplitude", "offset")
    assert program.arguments == (0.125, 0.25)
    drive_durations = [event.duration_cycles for event in program.schedule if event.kind == "drive"]
    assert drive_durations == [40, 40, 40]


def test_declared_float_array_lowers_with_flat_numeric_slots():
    expected = json.loads(Path(__file__).with_name("kernel_signature.json").read_bytes())[
        "float_array"
    ]
    program = float_array.lower(0.0625, Q[0], [0.125, 0.25], 40, 0.5)
    assert list(program.generic.parameters) == expected["runtime_numeric_slots"]
    assert list(program.arguments) == [0.0625, 0.125, 0.25, 0.5]
