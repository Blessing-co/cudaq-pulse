# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare CPU reference calls from the checked-in CUDA-Q Pulse examples."""

from __future__ import annotations

import ast
import io
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

CASES = {
    "cat-modeled-pump": {
        "source": "examples/cat/stabilized_cat.py",
        "line": 70,
        "dims": (16, 4),
        "description": "Two-photon pump and buffer drive for 1 µs with the buffer modeled.",
        "solver": "CPU dense, mapped coupling lines",
    },
    "cat-dispersive-ramsey": {
        "source": "examples/cat/dispersive_shift.py",
        "line": 116,
        "dims": (5, 12),
        "description": "500 ns storage Ramsey with a coupled five-level transmon in its ground state.",
        "solver": "CPU dense, exchange-coupled oscillators",
    },
    "neutral-blockade": {
        "source": "examples/neutral_atom/van_der_waals_blockade.py",
        "line": 102,
        "dims": (2, 2),
        "description": "Collective π pulse on two Rydberg atoms 5 µm apart under a global laser.",
        "solver": "CPU dense, neutral-atom van der Waals interaction",
    },
    "transmon-flux-cz": {
        "source": "examples/transmon/transmon_surface17_flux_cz.py",
        "line": 239,
        "dims": (3, 3),
        "description": "Surface-17 X2–D4 net-zero flux CZ from the |++⟩ conditional-phase probe.",
        "solver": "CPU dense, mapped coupling lines",
    },
    "transmon-repetition-syndrome": {
        "source": "docs/tutorials/scripts/realtime_decoding.py",
        "line": 182,
        "dims": (2, 2, 2, 2, 2),
        "description": "Five-transmon repetition round with a middle data flip and a local lookup decoder.",
        "solver": "CPU dense, measurement and decoder latency branches",
    },
}

# Top-level statements in these ranges prepare the exact original call. The
# ranges leave out reference calculations, earlier simulations and GPU setup.
_SOURCE_RANGES = {
    "cat-modeled-pump": ((1, 70),),
    "cat-dispersive-ramsey": ((1, 66), (98, 123)),
    "neutral-blockade": ((1, 104),),
    "transmon-flux-cz": ((1, 195), (219, 258)),
    "transmon-repetition-syndrome": ((34, 153), (174, 187), (252, 260)),
}


class _SimulationCallError(Exception):
    """Return control at the simulation call before the example evolves."""


def _capture(program: Any, *args: Any, **kwargs: Any) -> None:
    raise _SimulationCallError(program, args, kwargs)


def _reject(*args: Any, **kwargs: Any) -> None:
    raise RuntimeError("An unrelated simulation ran during workload preparation")


def prepare(case: str, repo_root: Path) -> tuple[Any, tuple[Any, ...], dict[str, Any]]:
    """Return the original ``pulse.simulate(program, *args, **kwargs)`` inputs.

    Use the pinned source checkout. Program lowering may occur during
    preparation, but this function performs no simulation.
    """
    spec = CASES[case]
    source = (Path(repo_root) / spec["source"]).resolve()
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    ranges = _SOURCE_RANGES[case]
    tree.body = [
        statement
        for statement in tree.body
        if any(start <= statement.lineno <= end for start, end in ranges)
    ]
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "pulse.simulate"
    ]
    if sum(call.lineno == spec["line"] for call in calls) != 1:
        raise ValueError(f"Expected a simulation call at {source}:{spec['line']}")
    for call in calls:
        hook = "_capture_call" if call.lineno == spec["line"] else "_reject_call"
        call.func = ast.copy_location(ast.Name(id=hook, ctx=ast.Load()), call.func)
    namespace = {
        "__name__": "__main__",
        "__file__": str(source),
        "_capture_call": _capture,
        "_reject_call": _reject,
    }
    code = compile(tree, str(source), "exec", dont_inherit=True)
    with redirect_stdout(io.StringIO()):
        try:
            exec(code, namespace)
        except _SimulationCallError as captured:
            program, args, kwargs = captured.args
            return program, args, kwargs
    raise RuntimeError(f"The simulation call at {source}:{spec['line']} did not run")
