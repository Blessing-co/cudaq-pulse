# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export the checked-in Pulse simulation inputs for offline inspection."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import subprocess
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cudaq_pulse as pulse
import numpy as np
from cpu_workloads import CASES as CPU_CASES
from cpu_workloads import prepare
from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline
from operator_qop import operator_qop

ROOT = Path(__file__).resolve().parents[3]
GPU_CASES = {
    "surface17-pair": ("examples/transmon/transmon_surface17_evolve_gpu.py", 35),
    "surface17-stabilizer": ("docs/tutorials/scripts/simulation_size-transmons.py", 33),
    "eight-qubit-ladder": ("tests/runtime/test_8qubit_gpu.py", 74),
    "pulse-trains-fused": ("tests/runtime/test_concurrent_runs_gpu.py", 47),
    "pulse-trains-dense": ("tests/runtime/test_concurrent_runs_gpu.py", 47),
    "batched-readout": ("tests/runtime/test_batched_branches_gpu.py", 45),
}
SOURCE_CASES = {
    "cat-buffer-eliminated": (
        "cat",
        "docs/tutorials/scripts/simulation_size-cat-qubits.py",
        89,
        "CPU effective buffer-loss model; uses a separate solver.",
    ),
    "cat-chain-trajectories": (
        "cat",
        "docs/targets/cat_qubits/cat_chain.rst",
        240,
        "Modeled buffers can use CPU quantum trajectories above the dense cutoff.",
    ),
    "neutral-array": (
        "neutral atom",
        "docs/tutorials/scripts/several_qubits-neutral-atoms.py",
        193,
        "Rydberg blockade and interaction sweeps on the neutral-atom CPU model.",
    ),
    "cpu-register-scaling": (
        "transmon",
        "benchmarks/simulation/simulate_scaling.py",
        4,
        "CPU timing driver for register size, levels, drive rounds, and shots.",
    ),
    "cpu-sweep-batching": (
        "transmon",
        "benchmarks/simulation/sweep_batching.py",
        4,
        "CPU timing driver for Rabi and Ramsey sweeps.",
    ),
    "surface17-full-cycle": (
        "transmon",
        "examples/transmon/transmon_surface17_surface_code_cycle.py",
        4,
        "Compiler and scheduling workload for the full chip, with idle CZ slots.",
    ),
    "qec-scaling": (
        "transmon",
        "benchmarks/simulation/qec_scaling.py",
        4,
        "Surface-code and gross-code compiler timing workload.",
    ),
    "gpu-decoder": (
        "transmon",
        "examples/27_realtime_decoding.py",
        221,
        "CPU pulse simulation and a separately accelerated CUDA-Q QEC decoder.",
    ),
}


class CaptureCompleteError(Exception):
    """Stop before the backend evolves the captured input."""


def catalog():
    return {
        **{
            name: {"source": source, "line": line, "modality": "transmon", "capture": "gpu"}
            for name, (source, line) in GPU_CASES.items()
        },
        **{name: {**entry, "capture": "cpu"} for name, entry in CPU_CASES.items()},
        **{
            name: {
                "source": source,
                "line": line,
                "modality": modality,
                "capture": "source only",
                "description": description,
            }
            for name, (modality, source, line, description) in SOURCE_CASES.items()
        },
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def describe_terms(terms):
    return [
        {
            "coefficient": [real, imaginary],
            "callback_id": callback_id,
            "callback_parameters": list(parameters),
            "factors": [
                {
                    "mode": mode,
                    "extent": extent,
                    "matrix_column_major": list(zip(entries[::2], entries[1::2], strict=True)),
                }
                for mode, extent, entries in factors
            ],
        }
        for real, imaginary, callback_id, parameters, factors in terms
    ]


def write_input(directory, operator_program, states, origin):
    dims, hamiltonian, collapse, start, end, steps, integrator = operator_program
    first = states[0]
    state_bytes = (
        np.concatenate([state.ravel(order="F") for state in states])
        .astype("<c16", copy=False)
        .tobytes()
    )
    (directory / "initial-state.bin").write_bytes(state_bytes)
    meta = {
        "mode_extents": list(dims),
        "start_ns": start,
        "end_ns": end,
        "step_count": steps,
        "integrator": integrator,
        "state": {
            "representation": "density matrix" if first.ndim == 2 else "state vector",
            "shape": list(first.shape),
            "type": "little-endian complex128",
            "order": "column-major",
            "batch_members": len(states),
            "bytes": len(state_bytes),
            "origin": origin,
        },
        "hamiltonian_terms": len(hamiltonian),
        "collapse_terms": len(collapse),
    }
    write_json(
        directory / "operator-program.json",
        {
            **meta,
            "hamiltonian_terms": describe_terms(hamiltonian),
            "collapse_terms": describe_terms(collapse),
        },
    )
    return meta


def surface17_program(workload):
    name, _ = GPU_CASES[workload]
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    namespace = {"pulse": pulse, "__file__": str(path)}
    if workload == "surface17-pair":
        start = text.index("qs = pulse.quantum_system(")
        stop = text.index("# The coupling turns", start)
        program = "scheduled"
    else:
        from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS

        start = text.index("system = pulse.quantum_system(")
        stop = text.index("\nmodel = system.model", start)
        namespace["CZ_LAYERS"] = CZ_LAYERS
        program = "program"
    exec(compile("\n" * text[:start].count("\n") + text[start:stop], str(path), "exec"), namespace)
    return namespace[program]


def simulate_gpu_program(program):
    pulse.simulate(program, backend="gpu", dt_ns=0.02, integrator="rk4")


def launch_directory(output, index):
    directory = output / f"{index + 1:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def capture_gpu(workload, output, full_ir):
    import gpu_regressions as regressions

    from tests.runtime.test_gpu_backend_logic import _CpuStandIn

    runtime = importlib.import_module("cudaq_pulse.runtime.simulate")
    jit = importlib.import_module("cudaq_pulse.runtime._jit")
    pipeline = MLIRPipeline()
    recorded = []
    replay_branches = workload == "batched-readout"

    def record(engine, text, states, mixed):
        module = pipeline.parse_to_module(text)
        directory = launch_directory(output, len(recorded))
        origin = (
            "CPU reference continuation" if replay_branches and recorded else "SDK initial state"
        )
        meta = write_input(directory, module.operator_program(), states, origin)
        meta["operator_lowering"] = os.environ.get("CUDAQ_PULSE_GPU_OPERATORS", "fused")
        qop = pipeline.run_pulse_to_qop(text)
        cudm = pipeline.run_qop_to_cudm(qop)
        for name, ir in (
            ("runtime-pulse.mlir", text),
            ("hamiltonian-qop.mlir", qop),
            ("cudm.mlir", cudm),
        ):
            (directory / name).write_text(ir, encoding="utf-8")
        if full_ir:
            llvm = module.run_full_lowering()
            (directory / "runtime-llvm.mlir").write_text(llvm, encoding="utf-8")
            meta["runtime_calls"] = len(re.findall(r"llvm\.call @cudm_", llvm))
        recorded.append(meta)
        if replay_branches:
            engine.arguments = []
            engine.runs = []
            return _CpuStandIn._execute(engine, text, states, mixed)
        raise CaptureCompleteError

    if workload.startswith("surface17-"):
        program = surface17_program(workload)
        (output / "scheduled-pulse.mlir").write_text(program.mlir(), encoding="utf-8")
        invocations = [partial(simulate_gpu_program, program)]
    elif workload == "eight-qubit-ladder":
        invocations = [regressions.eight_qubit_ladder]
    elif replay_branches:
        invocations = [
            partial(regressions.batched_branches, levels=3, t1_us=5.0, operators="fused")
        ]
    else:
        operators = workload.removeprefix("pulse-trains-")
        invocations = [
            partial(regressions.pulse_train, index, operators=operators)
            for index in range(regressions.PULSE_TRAIN_COUNT)
        ]

    with (
        patch.object(jit, "JITCompiler", return_value=None),
        patch.object(runtime._GpuBackend, "_execute", record),
    ):
        for invoke in invocations:
            before = len(recorded)
            try:
                invoke()
            except CaptureCompleteError:
                pass
            if len(recorded) == before:
                raise RuntimeError(f"{workload} did not reach the GPU launch boundary")
    return recorded


def lower_cudm_to_llvm(pipeline, cudm, mlir_opt):
    # Start with the exported cuDM module. run_full_lowering() would rerun
    # Pulse-to-QOp and rebuild the Hamiltonian from missing Pulse operations.
    module = pipeline.parse_to_module(cudm)
    module.run_passes(["cudm-to-llvm"])
    return subprocess.run(
        [
            mlir_opt,
            "--allow-unregistered-dialect",
            "--canonicalize",
            "--convert-arith-to-llvm",
            "--convert-func-to-llvm",
            "--reconcile-unrealized-casts",
        ],
        input=module.print(),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout


def capture_cpu(workload, output, full_ir, mlir_opt):
    runtime = importlib.import_module("cudaq_pulse.runtime.simulate")
    pipeline = MLIRPipeline()
    recorded = []

    def record(engine, state, entries, start, end):
        with engine.lock:
            engine.module.set_attributes(
                engine.base,
                runtime._interval_attributes(entries, start, end, engine.steps(start, end)),
            )
            text = engine.module.print()
            operators = engine.module.operator_program(engine.arguments)
        directory = launch_directory(output, 0)
        (directory / "runtime-pulse.mlir").write_text(text, encoding="utf-8")
        meta = write_input(directory, operators, [state], "SDK initial state")
        mixed = state.ndim == 2
        if engine.arguments or pipeline.parse_to_module(text).operator_program() != operators:
            # Coupling-line control is mapped by the CPU backend after
            # Pulse-to-QOp. Export its actual terms, including the mapped samples.
            qop = operator_qop(operators, mixed=mixed)
            meta["lowering_origin"] = "captured CPU operator tuple"
        else:
            qop = pipeline.run_pulse_to_qop(text)
            if mixed and not operators[2]:
                # Without collapse terms, cuDM would otherwise allocate a vector.
                qop = qop.replace(" attributes {", " attributes {qop.mixed_state, ", 1)
            meta["lowering_origin"] = "offline lowering of captured CPU interval"
        cudm = pipeline.run_qop_to_cudm(qop)
        (directory / "hamiltonian-qop.mlir").write_text(qop, encoding="utf-8")
        (directory / "cudm.mlir").write_text(cudm, encoding="utf-8")
        meta["operator_lowering"] = os.environ.get("CUDAQ_PULSE_GPU_OPERATORS", "fused")
        if full_ir:
            llvm = lower_cudm_to_llvm(pipeline, cudm, mlir_opt)
            (directory / "runtime-llvm.mlir").write_text(llvm, encoding="utf-8")
            meta["runtime_calls"] = len(re.findall(r"llvm\.call @cudm_", llvm))
        recorded.append(meta)
        raise CaptureCompleteError

    program, args, kwargs = prepare(workload, ROOT)
    with patch.object(runtime._CpuBackend, "evolve", record):
        try:
            pulse.simulate(program, *args, **kwargs)
        except CaptureCompleteError:
            pass
    if not recorded:
        raise RuntimeError(f"{workload} did not reach the CPU operator boundary")
    return recorded


def main():
    cases = catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Print the workload catalog")
    parser.add_argument(
        "--case", action="append", choices=cases, help="Capture a workload; repeat as needed"
    )
    parser.add_argument("--all", action="store_true", help="Capture every supported workload")
    parser.add_argument("--output", type=Path, help="Directory for IR, states, and the manifest")
    parser.add_argument(
        "--omit-llvm", action="store_true", help="Omit the optional LLVM text"
    )
    parser.add_argument(
        "--mlir-opt", default="mlir-opt", help="LLVM toolchain's mlir-opt for CPU-derived LLVM"
    )
    args = parser.parse_args()
    if args.list:
        print(json.dumps(cases, indent=2))
        return
    if args.output is None or not (args.case or args.all):
        parser.error("provide --output and either --case or --all")
    if args.case and args.all:
        parser.error("--case and --all are mutually exclusive")

    sys.path.insert(0, str(ROOT))
    chosen = args.case or [
        name for name, entry in cases.items() if entry["capture"] != "source only"
    ]
    for name in chosen:
        if cases[name]["capture"] == "source only":
            parser.error(f"{name} is documented in the catalog without a capture recipe")
    args.output.mkdir(parents=True, exist_ok=True)
    captures = {}
    for name in chosen:
        directory = args.output / name
        directory.mkdir(exist_ok=False)
        records = (
            capture_gpu(name, directory, not args.omit_llvm)
            if cases[name]["capture"] == "gpu"
            else capture_cpu(name, directory, not args.omit_llvm, args.mlir_opt)
        )
        captures[name] = records
        print(f"{name}: {len(records)} intervals")
    write_json(
        args.output / "manifest.json",
        {"sdk_version": pulse.__version__, "catalog": cases, "captures": captures},
    )


if __name__ == "__main__":
    main()
