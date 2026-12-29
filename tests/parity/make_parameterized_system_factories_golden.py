# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the Python built-in system families at multiple sizes and topologies."""

import json
from pathlib import Path

from cudaq_pulse import InvalidValueError, systems


def without_writer(system):
    record = system.as_dict()
    del record["written_by"]
    return record


def invalid(operation, *args, **kwargs):
    try:
        operation(*args, **kwargs)
    except InvalidValueError as error:
        return str(error)
    raise AssertionError("The oracle expected an invalid factory input")


def factory_fixture():
    examples = [
        systems.transmon_lattice(1),
        systems.transmon_lattice(5),
        systems.transmon_lattice(5, topology="ring"),
        systems.transmon_lattice(7, topology="grid"),
        systems.atom_array(5),
        systems.atom_array(7, grid=True),
        systems.cat_chain(1),
        systems.cat_chain(3),
    ]
    errors = {
        "empty_lattice": invalid(systems.transmon_lattice, 0),
        "short_ring": invalid(systems.transmon_lattice, 2, topology="ring"),
        "empty_array": invalid(systems.atom_array, 0),
        "empty_chain": invalid(systems.cat_chain, 0),
    }
    return {
        "systems": {system.name: without_writer(system) for system in examples},
        "errors": errors,
    }


def main():
    Path(__file__).with_name("parameterized_system_factories.json").write_text(
        json.dumps(factory_fixture(), allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
