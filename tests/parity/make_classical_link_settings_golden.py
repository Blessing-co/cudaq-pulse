# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python link construction, attributes, cost records, and refusals."""

import json
from pathlib import Path

from cudaq_pulse import Controller, InvalidValueError, Link, QuantumSystem, ns


def describe(link, controller_indices):
    return {
        "cost": link.cost(),
        "controllers": controller_indices,
        "plain": link.attribute(),
        "with_uncertainty": link.attribute(0.625, "readback"),
    }


def configuration_fixture():
    controller = Controller()
    explicit = Link(
        fixed_ns=6.5 * ns,
        bytes_per_ns=1.25,
        feedback_ns=1.0 * ns,
        slots=3,
        slot_bytes=96,
        controllers=[controller],
        per_controller=True,
    )
    record = {**explicit.cost(), "controllers": [0]}
    source = json.loads(
        (Path(__file__).with_name("systems") / "oscillator.system.json").read_text()
    )
    source["control_system"] = {"controllers": [{}], "links": {"readback": record}}
    control = QuantumSystem.from_dict(source).control_system
    loaded = control.links["readback"]
    indices = [control.controllers.index(item) for item in loaded.controllers]
    assert describe(explicit, [0]) == describe(loaded, indices)

    errors = {}
    for field, value in (
        ("fixed_ns", -0.5),
        ("bytes_per_ns", -1.0),
        ("feedback_ns", -0.25),
        ("slots", 0),
        ("slot_bytes", 24),
    ):
        try:
            Link(**{field: value})
        except InvalidValueError as error:
            errors[field] = str(error)
    result = {
        "default": describe(Link(), None),
        "explicit": describe(explicit, indices),
        "record": record,
        "errors": errors,
    }
    return result


def main():
    Path(__file__).with_name("classical_link_settings.json").write_text(
        json.dumps(configuration_fixture(), allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
