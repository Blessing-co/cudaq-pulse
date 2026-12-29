# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture a nonlinear pair control on complex and real scheduled samples."""

import json
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit

from tests.parity.make_static_coupling_operator_golden import complex_data
from tests.physics._sim import PASSES

FIXTURE = Path(__file__).with_name("arbitrary_coupling_control.json")


@pulse.kernel
def pumped(a, b, amplitude: float):
    first, second = get_drive_line(a), get_drive_line(b)
    pair = get_coupling_line(a, b)
    sync(first, second, pair)
    wait(first, 80)
    wait(second, 80)
    tone = pair.tone
    shift_phase(tone, 0.31)
    drive(pair, square(40, amplitude) + square(40, 0.21j), tone=tone)
    drive(pair, square(40, -0.33 + 0.42j), tone=tone)


@pulse.kernel
def baseband(a, b):
    first, second = get_drive_line(a), get_drive_line(b)
    pair = get_coupling_line(a, b)
    sync(first, second, pair)
    wait(first, 40)
    wait(second, 40)
    drive(pair, square(40, 0.4))


def capture():
    calls = []

    def operator(a, b):
        return (0.4 + 0.7j) * (a @ a @ b.conj().T)

    def control(samples):
        samples = np.asarray(samples)
        if samples.ndim:
            calls.append(
                [
                    "pump" if np.iscomplexobj(samples) else "baseband",
                    len(samples),
                    float(samples.flat[0].real),
                    float(samples.flat[0].imag),
                ]
            )
        if np.iscomplexobj(samples):
            x, y = samples.real, samples.imag
            return 1e6 + 18e6 * x * x + 9e6 * y + 1j * (7e6 * x - 13e6 * x * y)
        return 1e6 + 17e6 * samples * samples

    levels = {0: 3, 1: 2}
    qudits = {
        index: PhysicalQudit(index, frequency, 0.0, 0.0, anharmonicity_hz=None)
        for index, frequency in enumerate([4e9, 7.93e9])
    }
    plain = pulse.quantum_system(
        name="pair_control_callback",
        qudits=qudits,
        couplings=[Coupling((0, 1), 1e6)],
        model=OscillatorModel(levels=levels),
    )
    system = plain.replace(couplings=[Coupling((0, 1), 1e6, operator=operator, control=control)])
    initial = np.eye(6, dtype=np.complex128)[2]
    window_ns = 9.5
    cases = {}
    for label, kernel, arguments in (
        ("baseband", baseband, ()),
        ("pump_a", pumped, (0.26,)),
        ("pump_b", pumped, (0.41,)),
    ):
        program = pulse.compile(kernel, quantum_system=system, passes=PASSES).lower(
            *system.qudits, *arguments
        )
        calls.clear()
        result = pulse.simulate(program, initial_state=initial, t_end=window_ns * pulse.ns)
        cases[label] = {"density": complex_data(result.density_matrix), "calls": calls.copy()}
    return {
        "definition": plain.as_dict(),
        "window_ns": window_ns,
        "initial": complex_data(initial),
        "cases": cases,
    }


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps(capture(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
