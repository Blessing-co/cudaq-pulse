# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture coupling-line records, target settings, and timing from Python."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export
from cudaq_pulse.controller import ControllerLimitError, CouplingLine
from cudaq_pulse.ops import drive, get_coupling_line, get_drive_line, square
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

from tests.test_coupling_lines_control_system import _arms, _box, _system


@pulse.kernel
def baseband(first, second):
    drive(get_coupling_line(first), square(40, 0.05))
    drive(get_coupling_line(second, first), square(40, -0.025))


def overlapping_arms_voltage():
    # The other arm overlaps the rolled coupling pulses. The compact
    # coupling check switches to its per-execution walk for this schedule.
    system = _system(_box(CouplingLine(0, amplitude_per_volt=1.0, max_volts=0.075)))
    compiled = pulse.compile(_arms(100), quantum_system=system, schedule="alap", unroll_threshold=0)
    try:
        compiled.lower(*system.qudits)
    except ControllerLimitError as error:
        violations = error.violations
        return {
            "target": export(system),
            "code": error.code,
            "count": len(violations),
            "first": violations[0],
            "middle": violations[len(violations) // 2],
            "last": violations[-1],
        }
    raise AssertionError("the coupling voltage limit should reject pulses from both arms")


@pulse.kernel
def delayed_static(carrier, anchor):
    drive(get_coupling_line(carrier), square(20, 0.1))
    drive(get_drive_line(anchor), square(24, 0.15))


@pulse.kernel
def delayed_runtime(carrier: pulse.Qudit, anchor):
    drive(get_coupling_line(carrier), square(20, 0.1))
    drive(get_drive_line(anchor), square(24, 0.15))


def delayed_coupling_placement():
    system = _system(_box(CouplingLine(0, delay_ns=2.0)))
    options = {"quantum_system": system, "schedule": "asap"}
    program = pulse.compile(delayed_static, **options).lower(*system.qudits)
    # The Rust twin supplies the delay explicitly beside the target/1 document.
    undelayed = _system(_box(CouplingLine(0)))
    description = undelayed.as_dict()
    description.pop("written_by", None)
    target = export(undelayed)
    placement = next(line for line in target["coupling_lines"] if line["qudits"] == [0])
    line = next(line for line in program.lines if line.role == "coupling")
    try:
        pulse.compile(delayed_runtime, **options).lower(*system.qudits)
    except pulse.UnsupportedError as error:
        location = error.location
        source = Path(__file__).resolve()
        assert location is not None and Path(location.file).resolve() == source
        assert source.read_text(encoding="utf-8").splitlines()[location.line - 1].strip() == (
            location.source
        )
        return {
            "system": description,
            "placement": {
                "controller": line.controller,
                "delay_ns": line.delay_ns,
                "delay_cycles": round(line.delay_ns * system.clock_ghz),
                "grid_cycles": placement["grid_cycles"],
            },
            "schedule": [
                [event.kind, event.line, event.qudit, event.start_cycles, event.duration_cycles]
                for event in program.schedule
            ],
            "runtime_refusal": {
                "kind": type(error).__name__,
                "message": str(error),
                "location": {"path": location.path, "source": location.source},
            },
        }
    raise AssertionError("the delayed coupling line needs a static qudit in Python")


def configuration_fixture():
    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    exchange = ExchangeControl(
        unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
    )
    lines = [
        CouplingLine(
            0,
            amplitude_per_volt=-0.25,
            max_volts=2.0,
            max_volts_per_ns=1.0,
            sample_rate_ghz=1.0,
            cycles_per_timestep=4,
            min_idle_cycles=0,
            min_pulse_cycles=8,
            max_pulse_cycles=80,
            waveform_memory_samples=512,
        ),
        CouplingLine([1, 0]),
    ]
    base = pulse.Controller()
    controller = base.with_coupling_lines(reversed(lines))
    assert controller.as_dict() == pulse.Controller(coupling_lines=lines).as_dict()
    assert controller.with_coupling_lines(()).as_dict() == base.as_dict()
    try:
        controller.with_coupling_lines([lines[0], lines[0]])
    except pulse.InvalidValueError:
        pass
    else:
        raise AssertionError("duplicate coupling outputs were accepted")
    control = pulse.ControlSystem(controllers=[controller])
    cases = {}
    for name, wiring in (("implicit", None), ("declared", control)):
        system = pulse.quantum_system(
            name="coupling_lines",
            qudits={
                index: PhysicalQudit(
                    index, 5e9 + index * 1e8, 0.0, 0.0, anharmonicity_hz=-3e8, tuning=tuning
                )
                for index in range(2)
            },
            couplings=[Coupling([0, 1], 4e6, control=exchange)],
            control_system=wiring,
        )
        program = pulse.compile(baseband, quantum_system=system, schedule="asap").lower(
            *system.qudits
        )
        data = system.as_dict()
        data.pop("written_by", None)
        cases[name] = {
            "system": data,
            "lines": export(system)["coupling_lines"],
            "schedule": [
                [event.kind, event.line, event.qudit, event.start_cycles, event.duration_cycles]
                for event in program.schedule
            ],
        }
    fixture = {
        "cases": cases,
        "display": [str(line) for line in lines],
        "delayed": CouplingLine(0, delay_ns=1.5)._data(),
        "delayed_coupling_placement": delayed_coupling_placement(),
        "overlapping_arms_voltage": overlapping_arms_voltage(),
    }
    return fixture


def main():
    Path(__file__).with_name("coupling_line_configuration.json").write_text(
        json.dumps(configuration_fixture(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
