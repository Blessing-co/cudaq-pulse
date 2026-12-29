# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture public system constructor options through Python's typed inputs."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.classical import Link
from cudaq_pulse.quantum_systems import (
    Coupling,
    DragPulse,
    FluxCZ,
    PhysicalQudit,
    ReadoutPulse,
    ResidualZZ,
    TransmonModel,
)

from tests.parity.make_system_goldens import system_data

GOLDEN = Path(__file__).with_name("system_constructor_options.json")


def constructor_fixture():
    drive = {"duration_ns": 32.0, "sigma_ns": 8.0, "amplitude": 0.08}
    drive_second = {"duration_ns": 42.0, "sigma_ns": 10.5, "amplitude": 0.12}
    readout = {"duration_ns": 128.0, "amplitude": 0.04, "sigma_ns": 8.0, "integration_ns": 96.0}
    readout_second = {"duration_ns": 96.0, "amplitude": 0.06, "sigma_ns": 0.0}
    cz = {"duration_ns": 112.0, "buffer_ns": 2.0, "interaction_frequency_hz": 4.5e9}
    source = {
        "name": "constructor-options",
        "qudits": [
            {
                "index": index,
                "frequency_hz": frequency,
                "t1_us": 20.0,
                "t2_star_us": 10.0,
                "anharmonicity_hz": -2e8,
                "site": site,
            }
            for index, frequency, site in ((0, 4.8e9, 1), (2, 5.1e9, 0))
        ],
        "couplings": [{"qudits": [2, 0], "strength_hz": 2.5e6}],
        "residual_zz": [{"qudits": [0, 2], "rate_hz": -3e3, "levels": [1, 2]}],
        "model": {"kind": "transmon", "levels": {"0": 4, "2": 3}},
        "attribution": "Constructor parity fixture",
        "layout": [2, 0],
        "control_system": {
            "links": {"feedback": {"slot_bytes": 128, "slots": 2}},
            "max_concurrent_drives": 1,
        },
        "clock_ghz": 2.5,
        "frames": "bare",
        "sites": [[0.0, 0.0], [4.5, 0.0]],
        "zones": {"readout": [0, 1], "storage": [1]},
    }
    first, second = source["qudits"]
    qudits = {
        0: PhysicalQudit(
            **first,
            calibrations={
                pulse.gates.X: DragPulse(**drive),
                (pulse.gates.X, (1, 2)): DragPulse(**drive_second),
                pulse.gates.READOUT: ReadoutPulse(**readout),
                (pulse.gates.READOUT, (1, 2)): ReadoutPulse(**readout_second),
            },
        ),
        2: PhysicalQudit(**second),
    }
    (pair,) = source["couplings"]
    coupling = Coupling(**pair, calibrations={(pulse.gates.CZ, (1, 2)): FluxCZ(**cz)})
    control = source["control_system"]
    machine = pulse.ControlSystem(
        links={name: Link(**options) for name, options in control["links"].items()},
        max_concurrent_drives=control["max_concurrent_drives"],
    )
    custom = pulse.quantum_system(
        name=source["name"],
        qudits=qudits,
        couplings=[coupling],
        residual_zz=[ResidualZZ(**term) for term in source["residual_zz"]],
        model=TransmonModel(levels={int(q): n for q, n in source["model"]["levels"].items()}),
        attribution=source["attribution"],
        layout=source["layout"],
        control_system=machine,
        clock_ghz=source["clock_ghz"],
        frames=source["frames"],
        sites=source["sites"],
        zones=source["zones"],
    )
    from_target = pulse.QuantumSystem(
        custom._base_target,
        name=custom.name,
        layout=custom.layout,
        source=custom.source,
        control_system=machine,
        clock_ghz=custom.clock_ghz,
    )
    assert from_target.as_dict() == custom.as_dict()
    first["calibrations"] = [
        {"gate": "x", **drive},
        {"gate": "x", "transition": [1, 2], **drive_second},
        {"gate": "readout", **readout},
        {"gate": "readout", "transition": [1, 2], **readout_second},
    ]
    pair["calibrations"] = [{"gate": "cz", "transition": [1, 2], **cz}]
    found = custom.coupling(a=custom.qudits[1], b=custom.qudits[0])
    found_cz = found.get_calibration(gate=pulse.gates.CZ, transition=(1, 2))
    found_drive = custom.physical_qudits[0].get_calibration(gate=pulse.gates.X90, transition=(1, 2))
    try:
        found.get_calibration(gate=pulse.gates.CZ, transition=(0, 1))
    except pulse.NotFoundError:
        pass
    else:
        raise AssertionError("the constructor supplied no CZ calibration on (0, 1)")

    registered_source = {
        "name": "transmon_surface17",
        "calibration": "transmon_surface17",
        "measurement_run": "2022-a",
        "layout": [13, 0, 1],
    }
    registered = pulse.quantum_system(**registered_source)
    return {
        "custom": {
            "source": source,
            "system": system_data(custom, source),
            "coupling": list(found.qudits),
            "cz": {key: getattr(found_cz, key) for key in cz},
            "handle_calibrations": handle_calibrations(custom),
            "drive": {
                key: getattr(found_drive, key)
                for key in ("duration_ns", "sigma_ns", "amplitude", "beta_ns", "phase_rad")
            },
        },
        "registered": {
            "source": registered_source,
            "system": system_data(registered, registered_source),
        },
    }


def handle_calibrations(system):
    cases = []
    for logical, gate, transition, kind in (
        (1, pulse.gates.X, None, "drag"),
        (1, pulse.gates.Y90, (1, 2), "drag"),
        (1, pulse.gates.S, (1, 2), "virtual_z"),
        (1, pulse.gates.READOUT, None, "readout"),
        (1, pulse.gates.READOUT, (1, 2), "readout"),
        (0, pulse.gates.READOUT, None, None),
    ):
        options = {"gate": gate}
        if transition is not None:
            options["transition"] = transition
        try:
            pulse_ = system.qudits[logical].get_calibration(**options)
        except pulse.NotFoundError:
            assert kind is None
            fields = None
        else:
            assert kind is not None
            fields = {"kind": kind, **{key: getattr(pulse_, key) for key in pulse_._fields}}
        cases.append(
            {"logical": logical, "gate": gate.value, "transition": transition, "pulse": fields}
        )
    return cases


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(constructor_fixture(), indent=2, sort_keys=True) + "\n")
