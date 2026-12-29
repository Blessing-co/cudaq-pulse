# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python's custom coupling callback matrices and CPU results."""

import json
import re
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import Table

from tests.physics._sim import PASSES

FIXTURE = Path(__file__).with_name("static_coupling_operator.json")
CONTROLLED_FIXTURE = Path(__file__).with_name("controlled_coupling_operator.json")
INFERRED_TONE_FIXTURE = Path(__file__).with_name("inferred_coupling_pump.json")


@pulse.kernel
def idle_pair(a, b):
    wait(get_drive_line(a), 40)
    wait(get_drive_line(b), 40)


@pulse.kernel
def driven_baseband(a, b):
    first, second = get_drive_line(a), get_drive_line(b)
    pair = get_coupling_line(a, b)
    sync(first, second, pair)
    wait(first, 40)
    wait(second, 40)
    drive(pair, square(40, 0.4))


@pulse.kernel
def driven_pump(a, b):
    first, second = get_drive_line(a), get_drive_line(b)
    pair = get_coupling_line(a, b)
    sync(first, second, pair)
    wait(first, 40)
    wait(second, 40)
    tone = pair.tone
    shift_phase(tone, 0.31)
    drive(pair, square(40, 0.4), tone=tone)


def complex_data(values):
    return np.stack((values.real, values.imag), axis=-1).reshape(-1, 2).tolist()


def make_case(name, operator, levels, frequencies, basis_pair):
    qudits = {
        i: PhysicalQudit(i, frequency, 0.0, 0.0, anharmonicity_hz=None)
        for i, frequency in enumerate(frequencies)
    }
    strength = 8e6
    system = pulse.quantum_system(
        name=f"custom_{name}",
        qudits=qudits,
        couplings=[Coupling((0, 1), strength, operator=operator)],
        model=OscillatorModel(),
    )
    plain = system.replace(couplings=[Coupling((0, 1), strength)])
    da, db = levels
    local = [np.diag(np.sqrt(np.arange(1, n)), 1) for n in levels]
    lowerings = [np.kron(local[0], np.eye(db)), np.kron(np.eye(da), local[1])]
    initial = np.zeros(da * db, dtype=np.complex128)
    initial[list(basis_pair)] = 1.0 / np.sqrt(2)
    program = pulse.compile(idle_pair, passes=PASSES).lower(*system.qudits)
    result = pulse.simulate(program, levels=dict(enumerate(levels)), initial_state=initial)
    return {
        "name": name,
        "definition": plain.as_dict(),
        "frequencies": list(system.frequencies.values()),
        "levels": levels,
        "lowerings": [complex_data(matrix) for matrix in lowerings],
        "operator": complex_data(operator(*lowerings)),
        "initial": complex_data(initial),
        "density": complex_data(result.density_matrix),
    }


def capture():
    return [
        make_case(
            "diagonal",
            lambda a, b: a.conj().T @ a @ b.conj().T @ b,
            [2, 2],
            [4.0e9, 4.1e9],
            [1, 3],
        ),
        make_case(
            "rotating",
            lambda a, b: (0.4 + 0.7j) * (a @ a @ b.conj().T),
            [3, 2],
            [4.0e9, 7.93e9],
            [0, 2],
        ),
    ]


def capture_controlled():
    def operator(a, b):
        return (0.4 + 0.7j) * (a @ a @ b.conj().T)

    frequencies = [4e9, 7.93e9]
    levels = {0: 3, 1: 2}
    qudits = {
        i: PhysicalQudit(i, frequency, 0.0, 0.0, anharmonicity_hz=None)
        for i, frequency in enumerate(frequencies)
    }
    control = Table((-1.0, 0.0, 1.0), (-15e6, 0.0, 15e6))
    system = pulse.quantum_system(
        name="custom_controlled",
        qudits=qudits,
        couplings=[Coupling((0, 1), 0.0, operator=operator, control=control)],
        model=OscillatorModel(),
    )
    plain = system.replace(couplings=[Coupling((0, 1), 0.0, control=control)])
    initial = np.eye(6, dtype=np.complex128)[2]
    cases = {}
    for label, kernel in (("baseband", driven_baseband), ("pump", driven_pump)):
        program = pulse.compile(kernel, quantum_system=system, passes=PASSES).lower(*system.qudits)
        result = pulse.simulate(program, levels=levels, initial_state=initial)
        cases[label] = complex_data(result.density_matrix)
    return {
        "definition": plain.as_dict(),
        "levels": list(levels.values()),
        "initial": complex_data(initial),
        "cases": cases,
    }


def capture_inferred_tone():
    compiled_shapes, alternate_shapes = [], []

    def compiled_operator(a, b):
        compiled_shapes.append(a.shape)
        # A weak part turns at a different frequency. Its weight is below
        # the operator's decomposition cutoff.
        return (0.4 + 0.7j) * (a @ a @ b.conj().T) + 1e-16 * a

    def alternate_operator(a, b):
        alternate_shapes.append(a.shape)
        return 0.7 * (a @ a @ b.conj().T)

    frequencies = [4e9, 7.93e9]
    qudits = {
        index: PhysicalQudit(index, frequency, 0.0, 0.0, anharmonicity_hz=None)
        for index, frequency in enumerate(frequencies)
    }
    control = Table((-1.0, 0.0, 1.0), (-15e6, 0.0, 15e6))
    plain = pulse.quantum_system(
        name="inferred_pump",
        qudits=qudits,
        couplings=[Coupling((0, 1), 0.0, control=control)],
        model=OscillatorModel(levels={0: 3, 1: 2}),
    )
    changed = plain.replace(qudits={**qudits, 1: qudits[1].replace(frequency_hz=7.91e9)})
    system = plain.replace(couplings=[plain.couplings[0].replace(operator=compiled_operator)])
    alternate = changed.replace(
        couplings=[changed.couplings[0].replace(operator=alternate_operator)]
    )
    program = pulse.compile(driven_pump, quantum_system=system, passes=PASSES).lower(*system.qudits)
    mlir = program.mlir()
    tone = re.search(r"pulse.tone (%\w+), %\w+ \{pulse.coupling_tone = array<i64: ([^>]+)>", mlir)
    assert tone is not None
    setting = re.search(rf"{tone[1]} = arith.constant ([\deE.+-]+)", mlir)
    assert setting is not None
    followers = [int(value) for value in tone[2].split(",")]
    levels = [4, 2]
    initial = np.eye(np.prod(levels), dtype=np.complex128)[2]
    end_ns = 9.5
    result = pulse.simulate(
        program,
        levels=dict(enumerate(levels)),
        initial_state=initial,
        quantum_system=alternate,
        t_end=end_ns * pulse.ns,
    )
    return {
        "definition": plain.as_dict(),
        "alternate": changed.as_dict(),
        "frequency_hz": float(setting[1]),
        "followers": [followers[:2], followers[2:]],
        "compile_shape": sorted(set(compiled_shapes)),
        "alternate_shape": sorted(set(alternate_shapes)),
        "initial": complex_data(initial),
        "levels": levels,
        "end_ns": end_ns,
        "density": complex_data(result.density_matrix),
    }


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps(capture(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    CONTROLLED_FIXTURE.write_text(
        json.dumps(capture_controlled(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    INFERRED_TONE_FIXTURE.write_text(
        json.dumps(capture_inferred_tone(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
