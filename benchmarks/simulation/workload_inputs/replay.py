# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run an archived LLVM-dialect interval on the CUDA-Q Pulse GPU runtime."""

import argparse
import ctypes
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llvm", type=Path, help="Path to an archived runtime-llvm.mlir")
    args = parser.parse_args()

    program = json.loads(args.llvm.with_name("operator-program.json").read_text(encoding="utf-8"))
    initial = args.llvm.with_name("initial-state.bin").read_bytes()
    state = program["state"]
    if len(initial) != state["bytes"]:
        parser.error(f"initial-state.bin has {len(initial)} bytes, expected {state['bytes']}")

    from cudaq_pulse.runtime._jit import JITCompiler

    compiler = JITCompiler()
    runtime = compiler._runtime
    module = compiler._pipeline.jit_llvm_dialect(
        args.llvm.read_text(encoding="utf-8"), [str(runtime.path)]
    )

    count = state["batch_members"]
    buffer = ctypes.create_string_buffer(initial)
    if runtime.library.cudm_set_initial_state(buffer, len(initial), count) != 0:
        detail = runtime.library.cudm_last_error_message()
        raise SystemExit(detail.decode() if detail else "could not set the cuDensityMat state")

    extents = program["mode_extents"]
    results = compiler.load_and_run(
        module, qudit_count=len(extents), state_dim=math.prod(extents), count=count
    )
    shape = tuple(state["shape"])
    if any(result.shape != shape for result in results):
        raise SystemExit(f"cuDensityMat returned a state with unexpected shape; expected {shape}")
    print(f"Ran {len(results)} state(s) on GPU, each with shape {shape}.")


if __name__ == "__main__":
    main()
