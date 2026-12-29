# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write scheduled measurement and expectation references using Python simulation."""

import json
import math
import warnings
from dataclasses import asdict
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse import _target
from cudaq_pulse.ops import expectation  # noqa: F401 - resolved by the kernel tracer
from cudaq_pulse.quantum_systems import (
    Coupling,
    DispersiveReadout,
    MicrowaveDrive,
    PhysicalQudit,
    ResidualZZ,
    TransmonModel,
)
from cudaq_pulse.quantum_systems.drift import ConstantRate, Drift
from cudaq_pulse.systems import atom_array, cat_chain

GOLDEN = Path(__file__).with_name("simulation_ensemble.json")
OPTIONS_GOLDEN = Path(__file__).with_name("simulation_options.json")
DEFAULTS_GOLDEN = Path(__file__).with_name("simulation_defaults.json")
DYNAMICS_GOLDEN = Path(__file__).with_name("simulation_target_dynamics.json")
DIVERGENCE_GOLDEN = Path(__file__).with_name("fixtures") / "simulation_divergence.json"
RECORDS_GOLDEN = Path(__file__).with_name("simulation_records.json")
CODE_STATES_GOLDEN = Path(__file__).with_name("simulation_code_states.json")
SYSTEM = pulse.quantum_system(
    name="simulation-ensemble",
    clock_ghz=2.0,
    qudits={
        0: PhysicalQudit(
            0,
            4.0e9,
            0.0,
            0.0,
            anharmonicity_hz=-2.0e8,
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
    },
)


def pauli_z(a):
    return np.eye(len(a)) - 2 * a.conj().T @ a


@pulse.kernel
def swept_expectations(q, angle: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, angle / 20.0))
    before = expectation(q, pauli_z)
    sync(d, r)
    outcome = readout(r, square(32, 0.05))
    after = expectation(q, pauli_z)
    return outcome, before, after


def oracle(angle):
    """Run a resonant turn on a qubit with one expectation on each side of a readout."""
    result = pulse.simulate(swept_expectations, SYSTEM.qudits[0], angle, levels=2, dt_ns=0.05)
    return {
        "angle": angle,
        "measurements": [
            [m.readout, list(m.iteration), m.qudit, m.start_ns, m.end_ns]
            for m in result.measurements
        ],
        "branches": [
            [list(branch.levels), branch.probability, list(branch.values)]
            for branch in result.branches
        ],
        "density": [[float(z.real), float(z.imag)] for z in result.density_matrix.flat],
    }


@pulse.kernel
def delayed_readout(q):
    r = get_readout_line(q)
    wait(r, 32)
    readout(r, square(32, 0.05))


def option_results():
    """Exercise simulation options on a schedule with a delayed measurement."""
    program = delayed_readout.lower(SYSTEM.qudits[0])
    state = [math.sqrt(0.25), 1j * math.sqrt(0.75)]
    mixed = [[0.25, 0, 0], [0, 0.5, 0], [0, 0, 0.25]]
    common = dict(
        levels=2, initial_state=state, shots_count=1, seed=17, dt_ns=0.05, integrator="rk4"
    )
    return {
        "exact": pulse.simulate(program, branches="all", **common),
        "sampled": pulse.simulate(program, branches="sampled", **common),
        "mixed": pulse.simulate(
            program, levels={SYSTEM.qudits[0]: 3}, initial_state=mixed, dt_ns=0.05
        ),
        "cutoff": pulse.simulate(program, levels=2, initial_state=state, t_end=4.0, dt_ns=0.05),
        "near_limit": pulse.simulate(
            program, levels=2, initial_state=[[0.5, 0.5005j], [-0.5005j, 0.5]], t_end=0.0
        ),
    }


def option_case(result):
    return {
        "dims": list(result.dims),
        "times_ns": list(result.times_ns),
        "measurements": [
            [m.readout, list(m.iteration), m.qudit, m.start_ns, m.end_ns]
            for m in result.measurements
        ],
        "branches": [[list(branch.levels), branch.probability] for branch in result.branches],
        "density": [[float(z.real), float(z.imag)] for z in result.density_matrix.flat],
    }


def record_oracle():
    """Record two widths of a classical function with deterministic readout assignment."""

    @pulse.classical(max_latency_ns=20)
    def inspect_bits(bits: pulse.Bits) -> int:
        return sum(bits)

    @pulse.kernel
    def read_and_call(q):
        r = get_readout_line(q)
        first = readout(r, square(32, 0.05))
        inspect_bits.submit([first]).result()
        second = readout(r, square(32, 0.05))
        inspect_bits.submit([first, second]).result()

    qudit = SYSTEM.qudits[0]
    program = pulse.compile(read_and_call, quantum_system=SYSTEM, schedule="asap").lower(qudit)
    result = pulse.simulate(
        program,
        backend="cpu",
        levels=2,
        initial_state=[1, 0],
        readout={qudit: [[0, 1], [1, 0]]},
        shots_count=2,
        seed=7,
    )
    (branch,) = result.branches
    try:
        branch.answers("missing")
    except pulse.NotFoundError as error:
        missing = str(error)
    else:
        raise AssertionError("the branch accepted an unknown classical function")
    return {
        **option_case(result),
        "qudits": list(result.qudits),
        "acceptance": result.acceptance,
        "records": result.records.tolist(),
        "true_records": result.true_records.tolist(),
        "calls": [asdict(call) for call in branch.calls],
        "answers": branch.answers("inspect_bits"),
        "missing": missing,
    }


@pulse.kernel
def wait_on_two_carriers(high, low):
    wait(get_drive_line(high), 32)
    wait(get_drive_line(low), 32)


def code_state_oracle():
    """Project two different carriers and sample truncated cat code vectors."""
    source = {
        "name": "code-state-selection",
        "clock_ghz": 2.0,
        "qudits": [
            {
                "index": index,
                "frequency_hz": 4e9 + index * 1e8,
                "anharmonicity_hz": -2e8,
                "t1_us": 0.0,
                "t2_star_us": 0.0,
            }
            for index in (0, 2)
        ],
        "model": {"kind": "transmon", "levels": {"0": 3, "2": 2}},
    }
    system = pulse.QuantumSystem.from_dict(source)
    state = [0.5, 0.5j, math.sqrt(0.125), 0, 0, math.sqrt(0.375)]
    qudits = [system.qudits[i] for i in (0, 1)]
    result = pulse.simulate(wait_on_two_carriers, *qudits, initial_state=state, backend="cpu")
    projections = []
    for qudit in qudits:
        code = result.code_state(qudit=qudit)
        projections.append(
            {
                "qudit": qudit.index,
                "density": [[float(z.real), float(z.imag)] for z in code.density_matrix.flat],
                "leakage": code.leakage,
            }
        )

    cat_path = Path(__file__).with_name("systems") / "cat-model.json"
    cat = pulse.QuantumSystem.from_dict(json.loads(cat_path.read_bytes())).model
    vectors = []
    for index, levels in ((0, 4), (2, 7), (4, 1), (4, 3)):
        code = cat.code_states(qudit=index, levels=levels)
        vectors.append({"qudit": index, "levels": levels, "vectors": code.real.tolist()})
        assert not code.imag.any()
    try:
        cat.code_states(qudit=3, levels=4)
    except pulse.InvalidValueError as error:
        buffer_error = str(error)
    else:
        raise AssertionError("the buffer has no independent cat code")
    return {
        "system": source,
        "initial_state": [[complex(z).real, complex(z).imag] for z in state],
        "projections": projections,
        "cat_vectors": vectors,
        "cat_buffer_error": buffer_error,
    }


def default_options_oracle():
    system = pulse.quantum_system(
        name="scheduled-simulation-defaults",
        clock_ghz=2.0,
        qudits={
            carrier: PhysicalQudit(
                carrier,
                4.0e9 + carrier * 1.0e8,
                0.0,
                0.0,
                anharmonicity_hz=-2.0e8,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
                thermal_population=population,
            )
            for carrier, population in ((0, 0.4), (2, 0.2), (5, 0.25))
        },
        layout=[5, 0, 2],
        model=TransmonModel(levels={0: 4, 2: 2, 5: 3}),
    )
    high, low = system.qudits[0], system.qudits[2]
    program = wait_on_two_carriers.lower(high, low)
    results = {
        "defaults": pulse.simulate(program),
        "override_level": pulse.simulate(program, levels={high: 2}),
        "override_state": pulse.simulate(program, initial_state=[0, 1, 0, 0, 0, 0]),
    }
    return {
        "system": system.as_dict(),
        "cases": {
            name: {"qudits": list(result.qudits), "options": option_case(result)}
            for name, result in results.items()
        },
    }


@pulse.kernel
def wait_one(q):
    wait(get_drive_line(q), 32)


@pulse.kernel
def drive_one(q):
    drive(get_drive_line(q), square(32, 0.06))


@pulse.kernel
def drive_coupled_pair(high, low):
    drive(get_drive_line(high), square(32, 0.02))
    wait(get_drive_line(low), 32)


@pulse.kernel
def weak_shaped_drive(q):
    drive(get_drive_line(q), gaussian(800, 0.001, 120))


@pulse.kernel
def wait_on_three_carriers(high, middle, low):
    wait(get_drive_line(high), 32)
    wait(get_drive_line(middle), 32)
    wait(get_drive_line(low), 32)


def transition_dynamics_oracle():
    decay = {(0, 1): 0.4, (1, 0): 0.08, (2, 0): 0.055, (3, 2): 0.04}
    coherence = {
        "chain": {(0, 1): 0.05, (1, 2): 0.029, (2, 3): 0.024},
        "clique": {(0, 1): 0.055, (0, 2): 0.041, (1, 2): 0.03, (2, 3): 0.018},
        "disconnected": {(1, 2): 0.029},
    }
    systems = {
        name: pulse.quantum_system(
            name=f"transition-dynamics-{name}",
            clock_ghz=2.0,
            qudits={
                0: PhysicalQudit(
                    0,
                    4.0e9,
                    decay,
                    pairs,
                    t2_echo_us=(
                        {(0, 1): 0.08, (1, 2): 0.046, (2, 3): 0.033} if name == "chain" else None
                    ),
                    anharmonicity_hz=-1.2e8,
                    drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
                )
            },
            model=TransmonModel(levels={0: 4}),
        )
        for name, pairs in coherence.items()
    }
    schedules = {name: wait_one.lower(system.qudits[0]) for name, system in systems.items()}
    state = [0.5, 0.5j, -0.5, -0.5j]
    results = {
        name: pulse.simulate(program, initial_state=state, dt_ns=0.005)
        for name, program in schedules.items()
    }
    truncated_state = [1 / math.sqrt(3), 1j / math.sqrt(3), -1 / math.sqrt(3)]
    results["truncated_chain"] = pulse.simulate(
        schedules["chain"], levels=3, initial_state=truncated_state, dt_ns=0.005
    )
    results["echo_transition"] = pulse.simulate(
        schedules["chain"], initial_state=state, dt_ns=0.005, dephasing="t2_echo"
    )
    return systems, results


def alternate_dynamics_oracle():
    models = {}
    results = {}
    for name, template, state in (
        ("neutral_atoms", atom_array(2), [0.5, 0.5j, -0.5, 0.5j]),
        ("cat", cat_chain(1), [0, 0, 1, 0, 0, 0]),
    ):
        baseline = template.as_dict()
        baseline["name"] = f"simulation-{name}-baseline"
        baseline["frames"] = "bare"
        if name == "cat":
            baseline["model"]["levels"] = {"0": 3, "1": 2}
            baseline.pop("controls", None)
        original = pulse.QuantumSystem.from_dict(baseline)
        alternative = original.as_dict()
        alternative["name"] = f"simulation-{name}-alternative"
        if name == "cat":
            alternative["couplings"][0]["strength_hz"] = 6e6
        else:
            alternative["sites"][1][0] = 6.5
        simulated = pulse.QuantumSystem.from_dict(alternative)
        program = wait_on_two_carriers.lower(original.qudits[1], original.qudits[0])
        models[f"{name}_baseline"] = original
        models[f"{name}_alternative"] = simulated
        results[f"alternate_{name}"] = pulse.simulate(
            program, quantum_system=simulated, initial_state=state, dt_ns=0.005
        )
    return models, results


@pulse.kernel
def shape_cat_pump(storage, buffer, offset: float):
    storage_line = get_drive_line(storage)
    buffer_line = get_drive_line(buffer)
    pump_line = get_coupling_line(storage, buffer)
    sync(storage_line, buffer_line, pump_line)
    shift_frequency(buffer_line.tone, offset)
    drive(pump_line, gaussian(80, 0.8, 20), tone=pump_line.tone)
    drive(buffer_line, gaussian(80, -0.16, 20))


def eliminated_cat_oracle():
    modeled = cat_chain(1).as_dict()
    modeled["name"] = "simulation-shaped-cat"
    modeled["frames"] = "bare"
    modeled["model"]["levels"] = {"0": 4, "1": 3}
    original = pulse.QuantumSystem.from_dict(modeled)
    eliminated = original.as_dict()
    eliminated["name"] = "simulation-shaped-cat-eliminated"
    eliminated["model"]["buffer"] = "eliminated"
    system = pulse.QuantumSystem.from_dict(eliminated)
    cases = {}
    for name, offset in (("eliminated_cat", 0.0), ("detuned_eliminated_cat", 1e6)):
        program = shape_cat_pump.lower(original.qudits[0], original.qudits[1], offset)
        cases[name] = pulse.simulate(program, quantum_system=system, dt_ns=0.025)
    return {"shaped_cat": original, "eliminated_cat": system}, cases


@pulse.kernel
def readout_pair(first, second):
    readout(get_readout_line(first), square(32, 0.05))
    readout(get_readout_line(second), square(32, 0.05))


def modeled_readout_oracle():
    dispersive = pulse.quantum_system(
        name="simulation-readout-model",
        clock_ghz=2.0,
        qudits={
            carrier: PhysicalQudit(
                carrier,
                4.0e9 + carrier * 1.0e8,
                0.0,
                0.0,
                readout=DispersiveReadout(
                    frequency_hz=6.0e9 + carrier * 1.0e8,
                    confusion=[[0.0, 1.0], [1.0, 0.0]],
                ),
            )
            for carrier in range(2)
        },
        model=TransmonModel(levels={0: 2, 1: 2}),
    )
    fluorescence = atom_array(1)
    pair = readout_pair.lower(dispersive.qudits[0], dispersive.qudits[1])
    single = delayed_readout.lower(fluorescence.qudits[0])
    options = dict(initial_state=[0, 0, 0, 1], dt_ns=0.05)
    return {"dispersive": dispersive, "fluorescence": fluorescence}, {
        "modeled_dispersive": pulse.simulate(pair, readout="model", **options),
        "modeled_custom_assignment": pulse.simulate(
            pair, readout={dispersive.qudits[0]: [[1, 0], [0, 1]]}, **options
        ),
        "modeled_fluorescence": pulse.simulate(
            single, readout="model", initial_state=[0, 1], dt_ns=0.05
        ),
    }


def target_dynamics_oracle():
    def hardware(frames, override=False, spectator=True, separated=False):
        t1 = [0.0, 0.12, 0.06] if override else [0.08, 0.052, 0.06]
        t2 = [0.09, 0.025, 0.11] if override else [0.043, 0.071, 0.11]
        return pulse.quantum_system(
            name="simulation-target-dynamics",
            clock_ghz=2.0,
            frames=frames,
            qudits={
                carrier: PhysicalQudit(
                    carrier,
                    frequency,
                    t1[carrier],
                    t2[carrier],
                    t2_echo_us=([0.098, 0.08, 0.14][carrier] if frames == "bare" else None),
                    anharmonicity_hz=-2.0e8,
                    drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
                    thermal_population=population,
                )
                for carrier, frequency, population in (
                    (0, 4.0e9, 0.17),
                    (1, 6.1e9 if separated else 4.008e9, 0.09),
                    (2, 4.032e9, 0.3),
                )
                if spectator or carrier != 2
            },
            model=TransmonModel(levels={0: 2, 1: 2, 2: 2}),
            couplings=[
                Coupling((0, 1), strength_hz=0.0 if override else 8.5e6),
                *([Coupling((1, 2), strength_hz=11e6)] if spectator else []),
            ],
            residual_zz=[ResidualZZ((0, 1), rate_hz=0.0 if override else 1.7e6)],
        )

    mixed_layout = pulse.quantum_system(
        name="partial-dressed-layout",
        clock_ghz=2.0,
        frames="dressed",
        qudits={
            index: PhysicalQudit(
                index,
                hz,
                0.0,
                0.0,
                anharmonicity_hz=-2.1e8,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for index, hz in enumerate((4.0e9, 4.06e9, 4.12e9, 4.19e9))
        },
        model=TransmonModel(levels={index: 2 for index in range(4)}),
        couplings=[
            Coupling((0, 1), strength_hz=7e6),
            Coupling((1, 2), strength_hz=9e6),
            Coupling((2, 3), strength_hz=12e6),
        ],
    )
    bare = hardware("bare")
    separated = hardware("bare", spectator=False, separated=True)
    dressed = hardware("dressed")
    dressed_complete = hardware("dressed", spectator=False)
    moved = pulse.quantum_system(
        name="simulation-alternate-system",
        clock_ghz=1.8,
        frames="bare",
        qudits={
            carrier: PhysicalQudit(
                carrier,
                hz,
                0.083,
                0.046,
                anharmonicity_hz=-1.8e8,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=0.53),
                thermal_population=0.12,
            )
            for carrier, hz in ((0, 4.002e9), (1, 4.017e9))
        },
        model=TransmonModel(levels={0: 2, 1: 3}),
    )
    pair = wait_on_two_carriers.lower(bare.qudits[1], bare.qudits[0])
    separated_pair = drive_coupled_pair.lower(separated.qudits[1], separated.qudits[0])
    single = wait_one.lower(bare.qudits[0])
    dressed_single = drive_one.lower(dressed.qudits[1])
    dressed_pair = wait_on_two_carriers.lower(
        dressed_complete.qudits[1], dressed_complete.qudits[0]
    )
    moved_drive = drive_one.lower(bare.qudits[1])
    partial_pair = wait_on_two_carriers.lower(mixed_layout.qudits[1], mixed_layout.qudits[0])
    partial_triple = wait_on_three_carriers.lower(
        mixed_layout.qudits[2], mixed_layout.qudits[1], mixed_layout.qudits[0]
    )
    transition_systems, transition_results = transition_dynamics_oracle()
    alternate_systems, alternate_results = alternate_dynamics_oracle()
    eliminated_systems, eliminated_results = eliminated_cat_oracle()
    readout_systems, readout_results = modeled_readout_oracle()
    qubit_state = [math.sqrt(0.4), 1j * math.sqrt(0.6)]
    pair_state = [0.5, 0.5j, -0.5, 0.5j]
    echo_drift = Drift({0: {"t2_echo_us": ConstantRate(0.015, pulse.s)}}, seed=5)
    results = {
        "accuracy_shaped_drive": pulse.simulate(
            weak_shaped_drive.lower(SYSTEM.qudits[0]), levels=2, accuracy=1e-10
        ),
        "adaptive_large_shaped_drive": pulse.simulate(
            weak_shaped_drive.lower(SYSTEM.qudits[0]), levels=5
        ),
        "decay": pulse.simulate(single, initial_state=qubit_state, dt_ns=0.02),
        "echo_scalar": pulse.simulate(
            single, initial_state=qubit_state, dt_ns=0.02, dephasing="t2_echo"
        ),
        "echo_drift": pulse.simulate(
            single,
            quantum_system=echo_drift(bare, 0.8 * pulse.s),
            initial_state=qubit_state,
            dt_ns=0.02,
            dephasing="t2_echo",
        ),
        "coupled": pulse.simulate(pair, initial_state=pair_state, dt_ns=0.02),
        "default_timestep": pulse.simulate(separated_pair, initial_state=pair_state),
        "overrides": pulse.simulate(
            pair,
            quantum_system=hardware("bare", override=True),
            initial_state=pair_state,
            dt_ns=0.02,
        ),
        "alternate_removed_interactions": pulse.simulate(
            pair, quantum_system=moved, levels=2, initial_state=pair_state, dt_ns=0.005
        ),
        "alternate_detuned_drive": pulse.simulate(moved_drive, quantum_system=moved, dt_ns=0.005),
        "dressed_spectators": pulse.simulate(dressed_single, initial_state=qubit_state, dt_ns=0.02),
        "dressed_complete": pulse.simulate(dressed_pair, initial_state=pair_state, dt_ns=0.02),
    }
    results["partial_dressed_pair"] = pulse.simulate(
        partial_pair, initial_state=pair_state, dt_ns=0.005
    )
    results["partial_dressed_qutrits"] = pulse.simulate(
        partial_pair,
        levels=3,
        initial_state=[1 / math.sqrt(3), 0, 1j / math.sqrt(3), 0, 0, 0, -1 / math.sqrt(3), 0, 0],
        dt_ns=0.005,
    )
    results["partial_dressed_triple"] = pulse.simulate(
        partial_triple,
        initial_state=[0, 0.5, 0.5j, -0.5, 0.5, 0, 0, 0],
        dt_ns=0.005,
    )
    results.update(transition_results)
    results.update(alternate_results)
    results.update(eliminated_results)
    results.update(readout_results)
    warning_messages = {}
    for name, program, state, step in (
        (
            "coarse_ladder",
            wait_one.lower(transition_systems["chain"].qudits[0]),
            [0.5, 0.5j, -0.5, -0.5j],
            0.25,
        ),
        ("coarse_exchange", pair, pair_state, 8.0),
    ):
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always", pulse.PulseWarning)
            results[name] = pulse.simulate(program, initial_state=state, dt_ns=step)
        (message,) = [
            str(item.message) for item in raised if isinstance(item.message, pulse.PulseWarning)
        ]
        warning_messages[name] = message
    missing_echo = {}
    for name, system in (
        ("dressed", dressed),
        ("disconnected", transition_systems["disconnected"]),
    ):
        try:
            pulse.simulate(wait_one.lower(system.qudits[0]), dephasing="t2_echo")
        except pulse.InvalidValueError as error:
            missing_echo[name] = str(error)
        else:
            raise AssertionError(f"{name} without Hahn-echo T2 unexpectedly simulated")
    try:
        pulse.simulate(pair, quantum_system=transition_systems["chain"])
    except pulse.InvalidValueError as error:
        missing_carrier = str(error)
    else:
        raise AssertionError("alternate system without a scheduled carrier unexpectedly simulated")
    return {
        "systems": {
            "accuracy": SYSTEM.as_dict(),
            "bare": bare.as_dict(),
            "separated": separated.as_dict(),
            "dressed": dressed.as_dict(),
            "dressed_complete": dressed_complete.as_dict(),
            "mixed_layout": mixed_layout.as_dict(),
            "moved": moved.as_dict(),
            **{name: system.as_dict() for name, system in transition_systems.items()},
            **{name: system.as_dict() for name, system in alternate_systems.items()},
            **{name: system.as_dict() for name, system in eliminated_systems.items()},
            **{name: system.as_dict() for name, system in readout_systems.items()},
        },
        "cases": {
            name: {"qudits": list(result.qudits), "options": option_case(result)}
            for name, result in results.items()
        },
        "missing_echo": missing_echo,
        "missing_carrier": missing_carrier,
        "coarse_step_warnings": warning_messages,
    }


def divergence_oracle():
    """A shaped drive with five levels overflows both frontends' dense CPU stepper."""

    @pulse.kernel
    def weak_shaped_drive(q):
        drive(get_drive_line(q), gaussian(400, 1e-6, 80.0))

    program = weak_shaped_drive.lower(SYSTEM.qudits[0])
    coarse_dt_ns = 1.0
    fine_dt_ns = 0.025
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pulse.PulseWarning)
        try:
            pulse.simulate(program, levels=5, dt_ns=coarse_dt_ns)
        except pulse.ExecutionError as error:
            assert getattr(error, "code", None) is None
            assert error.location is None
            assert not error.problems
            message = str(error)
        else:
            raise AssertionError("the coarse CPU simulation unexpectedly succeeded")
    with warnings.catch_warnings():
        warnings.simplefilter("error", pulse.PulseWarning)
        fine = pulse.simulate(program, levels=5, dt_ns=fine_dt_ns)
    assert np.isfinite(fine.density_matrix).all()
    return {"coarse_dt_ns": coarse_dt_ns, "fine_dt_ns": fine_dt_ns, "message": message}


if __name__ == "__main__":
    fixture = {
        "target": _target.export(SYSTEM),
        "cases": [oracle(angle) for angle in (math.pi / 3, math.pi / 2, 2.0)],
    }
    GOLDEN.write_text(json.dumps(fixture, sort_keys=True, separators=(",", ":")) + "\n")
    option_cases = {
        name: option_case(result) for name, result in option_results().items() if name != "sampled"
    }
    OPTIONS_GOLDEN.write_text(
        json.dumps(option_cases, sort_keys=True, separators=(",", ":")) + "\n"
    )
    DEFAULTS_GOLDEN.write_text(
        json.dumps(default_options_oracle(), sort_keys=True, separators=(",", ":")) + "\n"
    )
    DYNAMICS_GOLDEN.write_text(
        json.dumps(target_dynamics_oracle(), sort_keys=True, separators=(",", ":")) + "\n"
    )
    DIVERGENCE_GOLDEN.write_text(json.dumps(divergence_oracle(), indent=2, sort_keys=True) + "\n")
    RECORDS_GOLDEN.write_text(json.dumps(record_oracle(), indent=2, sort_keys=True) + "\n")
    CODE_STATES_GOLDEN.write_text(json.dumps(code_state_oracle(), indent=2, sort_keys=True) + "\n")
