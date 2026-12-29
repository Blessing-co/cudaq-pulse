# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record typed component copies with selected fields replaced."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Amplifier, DragPulse, Drive, FluxCZ, MicrowaveDrive
from cudaq_pulse.quantum_systems.neutral_atom import FluorescenceReadout
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning, Table

GOLDEN = Path(__file__).with_name("system_component_replacements.json")


def model_record_replacements():
    source = {
        "name": "editable_records",
        "model": {"kind": "transmon"},
        "clock_ghz": 2.0,
        "qudits": [
            {"index": 0, "frequency_hz": 5.0e9, "t1_us": 20.0, "t2_star_us": 30.0},
            {"index": 1, "frequency_hz": 5.3e9, "t1_us": 21.0, "t2_star_us": 31.0},
        ],
        "couplings": [
            {
                "qudits": [0, 1],
                "strength_hz": 5.5e6,
                "calibrations": [
                    {"gate": "cz", "duration_ns": 80.0},
                    {"gate": "cz", "transition": [1, 2], "duration_ns": 90.0},
                ],
            }
        ],
    }
    source["qudits"][0]["calibrations"] = [
        {"gate": "x", "duration_ns": 32.0, "sigma_ns": 8.0, "amplitude": 0.2},
        {"gate": "z", "phase_rad": 0.25},
        {"gate": "z", "transition": [1, 2], "phase_rad": 0.5},
    ]
    system = pulse.QuantumSystem.from_dict(source)
    original = system.as_dict()
    qudit = system.physical_qudits[0].replace(
        label="updated",
        t1_us=28.0,
        metadata={"run": "B"},
        calibrations={
            "x": DragPulse(duration_ns=32.0, sigma_ns=8.0, amplitude=0.25),
            ("z", (1, 2)): None,
            "y90": DragPulse(duration_ns=24.0, sigma_ns=6.0, amplitude=0.125),
        },
    )
    coupling = system.couplings[0].replace(
        strength_hz=4.0e6,
        calibrations={"cz": FluxCZ(duration_ns=88.0), ("cz", (2, 3)): None},
    )
    updated = pulse.quantum_system(
        name=system.name,
        clock_ghz=system.clock_ghz,
        qudits={0: qudit, 1: system.physical_qudits[1]},
        couplings=[coupling],
    ).as_dict()
    assert system.as_dict() == original
    return {"before": source, "qudit": updated["qudits"][0], "coupling": updated["couplings"][0]}


def readout_record_replacements():
    cases = [
        (
            "readout-crosstalk.json",
            1,
            {
                "frequency_hz": None,
                "depletion_ns": 17.0,
                "delay_ns": 6.5,
                "phase_rad": -0.0,
                "confusion": [[0.85, 0.15], [0.18, 0.82]],
            },
        ),
        ("neutral-atom.json", 0, {"error_1to0": 0.35}),
    ]
    records = []
    for source, carrier, changes in cases:
        system = pulse.QuantumSystem.load(GOLDEN.parent / "systems" / source)
        original = system.as_dict()
        qudit = system.physical_qudits[carrier]
        readout = qudit.readout.replace(**changes)
        edited = qudit.replace(readout=readout)
        updated = system.replace(qudits={**system.physical_qudits, carrier: edited})
        updated_qudits = updated.as_dict()["qudits"]
        assert system.as_dict() == original
        records.append(
            {
                "source": source,
                "carrier": carrier,
                "changes": changes,
                "readout": next(q["readout"] for q in updated_qudits if q["index"] == carrier),
            }
        )
    return records


def replacement_fixture():
    amplitude = 0.25
    cases = {
        "drive": (Drive(amplitude_scale_rad_per_ns=0.8), {"amplitude_scale_rad_per_ns": 1.25}),
        "microwave": (
            MicrowaveDrive(amplitude_scale_rad_per_ns=0.9),
            {"amplitude_scale_rad_per_ns": None},
        ),
        "amplifier": (Amplifier(gain_db=18.0, noise_temperature_k=0.9), {"gain_db": 21.0}),
        "fluorescence": (FluorescenceReadout(error_1to0=0.1, error_0to1=0.2), {"error_1to0": 0.35}),
        "table": (
            Table([-1.0, 0.0, 1.0], [4.7e9, 4.9e9, 5.1e9], source="cooldown A"),
            {"values": [4.6e9, 4.8e9, 5e9]},
        ),
        "exchange": (
            ExchangeControl(
                unit="volt",
                amplitudes=[-1.0, 0.0, 1.0],
                exchange_hz=[-500.0, 200.0, 800.0],
                source="sweep A",
            ),
            {"unit": "mV", "exchange_hz": [-400.0, 100.0, 900.0]},
        ),
        "flux": (
            FluxTuning(
                ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.5, source="fit A"
            ),
            {"idle_flux": 0.2, "source": "fit B"},
        ),
    }

    def fields(component):
        return {name: getattr(component, name) for name in component._fields}

    records = {}
    for name, (component, changes) in cases.items():
        original = fields(component)
        after = component.replace(**changes)
        assert fields(component) == original
        assert type(after) is type(component)
        records[name] = {"before": original, "changes": changes, "after": fields(after)}
        if name == "table":
            records[name]["at"] = after(amplitude)
        elif name == "exchange":
            records[name]["at"] = after.at(amplitude).exchange_hz
        elif name == "flux":
            records[name]["at"] = after.frequency_at(amplitude)
    return {
        "amplitude": amplitude,
        "components": records,
        "model_records": model_record_replacements(),
        "readout_records": readout_record_replacements(),
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(replacement_fixture(), indent=2, sort_keys=True) + "\n")
