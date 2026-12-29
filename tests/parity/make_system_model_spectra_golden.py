# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python energy ladders, transition frequencies, and model validation."""

import json
import math
from pathlib import Path

from cudaq_pulse import InvalidValueError, QuantumSystem, quantum_system
from cudaq_pulse.quantum_systems import Offset, PhysicalQudit
from cudaq_pulse.quantum_systems.models import OscillatorModel, SimulationModel, TransmonModel


def describe(model, qudit, levels):
    try:
        energies = model.energies_hz(qudit, levels)
        transitions = model.transitions_hz(qudit, levels)
    except InvalidValueError as error:
        return {"error": str(error)}
    return {
        "energies_hz": energies,
        "transitions_hz": [[list(pair), hz] for pair, hz in transitions.items()],
        "per_transition": getattr(transitions, "per_transition", False),
    }


def transition_tables():
    systems = [
        quantum_system(
            "logical_order",
            qudits={
                0: PhysicalQudit(0, 5e9, 0.0, 0.0, anharmonicity_hz=-2.5e8),
                2: PhysicalQudit(2, 5.3e9, 0.0, 0.0, anharmonicity_hz=-1.5e8),
            },
            model=TransmonModel({2: 4}),
            layout=[2, 0],
        ),
        quantum_system("empty", qudits={}, model=TransmonModel()),
    ]
    result = []
    for system in systems:
        source = system.as_dict()
        source.pop("written_by", None)
        if not system.layout:
            source.pop("layout", None)
        table = QuantumSystem.from_dict(source).transition_freq
        result.append(
            {
                "system": source,
                "shape": table.shape,
                "values": [None if math.isnan(value) else float(value) for value in table.flat],
            }
        )
    return result


def spectra_fixture():
    fixtures = Path(__file__).with_name("systems")
    models = {
        "generic": SimulationModel({2: 4}),
        "oscillator": OscillatorModel({2: 4}),
        "transmon": TransmonModel({2: 4}),
    }
    qudits = {
        "nonlinear": PhysicalQudit(0, 5e9, 0.0, 0.0, anharmonicity_hz=-250e6),
        "offset": PhysicalQudit(2, Offset(-125e6), 0.0, 0.0, anharmonicity_hz=16e6),
        "no_anharmonicity": PhysicalQudit(0, 5e9, 0.0, 0.0),
    }
    cases = {
        name: {
            qudit_name: [describe(model, qudit, levels) for levels in (2, 4)]
            for qudit_name, qudit in qudits.items()
        }
        for name, model in models.items()
    }
    own_carriers = PhysicalQudit(0, None, 0.0, 0.0)
    cases["transmon"]["own_carriers"] = [describe(models["transmon"], own_carriers, 4)]

    for name, filename in (("cat", "cat-model.json"), ("atom", "neutral-atom.system.json")):
        system = QuantumSystem.from_dict(json.loads((fixtures / filename).read_text()))
        models[name] = system.model
        qudit = system.physical_qudits[0]
        cases[name] = {"system_qudit": [describe(system.model, qudit, levels) for levels in (2, 4)]}

    levels = {
        name: {
            "default": model.levels,
            "by_qudit": [model.levels_of(qudit) for qudit in (0, 2, 99)],
            "default_transition": model.default_transition,
        }
        for name, model in models.items()
    }
    invalid = []
    for overrides in ({-1: 2}, {2: 1}):
        try:
            SimulationModel(overrides)
        except InvalidValueError as error:
            invalid.append(str(error))
    return {
        "spectra": cases,
        "levels": levels,
        "invalid_overrides": invalid,
        "transition_tables": transition_tables(),
    }


def main():
    Path(__file__).with_name("system_model_spectra.json").write_text(
        json.dumps(spectra_fixture(), allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
