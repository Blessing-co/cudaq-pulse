# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python control-system and update-bus records for typed Rust access."""

import json
from pathlib import Path

from cudaq_pulse import (
    Capability,
    Controller,
    ControlSystem,
    InvalidValueError,
    Link,
    Processor,
    QuantumSystem,
)
from cudaq_pulse.controller import OpCycles, UpdateBus


def configuration_fixture():
    bus = UpdateBus(drive_lines=[1, 0], readout_lines=[1], cycles_per_update=4)
    processor = Processor(
        links=["zeta", 1],
        clock_ghz=0.25,
        cycles_per_op=OpCycles(div=4, add=0),
        unsupported=["loop", "sqrt"],
        max_concurrent_calls=2,
        max_ops_per_function=80,
        max_ops_total=120,
        max_state_bytes_per_function=32,
        max_state_bytes_total=50,
        max_calls_per_shot=4,
        max_bytes_per_shot=1200,
        fixed_cost_only=True,
        dispatch_keys={"measure": 3},
    )
    controller = Controller(
        clock_ghz=2.0,
        drive_lines=[0, 1],
        readout_lines=[0, 1],
        update_buses=[bus],
        processors=[processor],
        supports=["play", "wait", "play", "runtime_frequency", "runtime_phase"],
        detectors={0: 4, 1: 4},
        max_line_instructions={"drive": 64, "readout": 33, "coupling": 12},
    )
    control = ControlSystem(
        controllers=[controller],
        links={"zeta": Link(fixed_ns=6.5, controllers=[controller]), "alpha": Link()},
        max_concurrent_drives=2,
        max_concurrent_readouts=1,
        line_switch_penalty_cycles=3,
        reference_clock_ghz=1.0,
    )
    failures = {}
    for name, options in (
        ("no_lines", {}),
        ("negative_carrier", {"drive_lines": [-1]}),
        ("repeated_carrier", {"readout_lines": [1, 1]}),
        ("zero_cycles", {"readout_lines": [0], "cycles_per_update": 0}),
    ):
        try:
            UpdateBus(**options)
        except InvalidValueError as error:
            failures[name] = str(error)
    fixture = {
        "control": control.as_dict(),
        "link_order": list(control.links),
        "bus_repr": repr(bus),
        "processor_repr": repr(processor),
        "processor_default": [Processor().as_dict(), repr(Processor())],
        "supports": {
            str(capability): controller.supports_capability(capability) for capability in Capability
        },
        "failures": failures,
        "display": display_cases(control),
    }
    return fixture


def display_cases(configured):
    multiple = {
        "controllers": [
            {
                "clock_ghz": 2,
                "waveform_memory": "shared",
                "persistent_frames": True,
                "drive_lines": [0],
                "readout_lines": [0],
                "peer_latency_cycles": {"1": 0},
                "model": "drive's model",
                "coupling_lines": [{"qudits": [0]}],
            },
            {
                "clock_ghz": 1.0,
                "drive_lines": [1],
                "readout_lines": [1],
                "supports": [],
                "shot": {"overhead": 8.0, "programs_per_shot": 2},
            },
        ],
        "links": {
            "shared": {"fixed_ns": 8, "slots": 2, "controllers": [1, 0]},
            "clock_link": {"feedback_ns": 1.2e-5, "per_controller": True},
        },
    }
    document = json.loads(
        (Path(__file__).with_name("systems") / "oscillator.system.json").read_text(encoding="utf-8")
    )
    tunings = json.loads(
        Path(__file__).with_name("coupling_line_configuration.json").read_text(encoding="utf-8")
    )["cases"]["declared"]["system"]["tunings"]
    cases = {}
    for name, record in (
        ("default", {"controllers": [{}], "links": {"default": {}}}),
        ("configured", configured.as_dict()),
        ("multiple", multiple),
    ):
        setup = {"tunings": tunings} if name == "multiple" else {}
        loaded = QuantumSystem.from_dict(
            {**document, **setup, "control_system": record}
        ).control_system
        cases[name] = {
            **setup,
            "control": repr(loaded),
            "controllers": [repr(controller) for controller in loaded.controllers],
            "links": {key: repr(link) for key, link in loaded.links.items()},
        }
        if name != "configured":
            cases[name]["record"] = record
    return cases


def main():
    Path(__file__).with_name("control_configuration.json").write_text(
        json.dumps(configuration_fixture(), allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
