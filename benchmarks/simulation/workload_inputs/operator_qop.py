# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serialize a captured CPU operator program for offline MLIR lowering.

This representation starts after CPU-specific waveform mapping. Lowering it to
cuDensityMat and LLVM does not mean the original Pulse program has a supported
GPU execution path.
"""

from __future__ import annotations

import json
import struct


def _value(lines, operation):
    name = f"%v{len(lines)}"
    lines.append(f"    {name} = {operation}")
    return name


def _product(lines, leaves, term):
    real, imaginary, callback, parameters, factors = term
    if callback:
        if (real, imaginary) != (1.0, 0.0):
            raise ValueError("QOp callback scalars require a unit constant prefactor")
        if callback & 0x400:
            raise ValueError("Unmapped coupling callbacks must be resolved by the CPU model")
        payload = ", ".join(f"{value:.17e}" for value in parameters)
        array = f"array<f64: {payload}>" if parameters else "array<f64>"
        attributes = f"cudm.callback_kind = {callback} : i32, cudm.callback_params = {array}"
        scalar = _value(
            lines, f"qop.callback_scalar @operator_term_{len(lines)} {{{attributes}}} : !qop.scalar"
        )
    else:
        attributes = f"real = {real:.17e} : f64, imag = {imaginary:.17e} : f64"
        scalar = _value(lines, f"qop.const_scalar {{{attributes}}} : !qop.scalar")

    matrices = []
    for mode, extent, entries in factors:
        # The native tuple already stores each factor column-major with
        # interleaved real/imaginary f64 entries, as qop.matrix_leaf expects.
        data = struct.pack(f"<{len(entries)}d", *entries).hex()
        key = (mode, extent, data)
        if key not in leaves:
            tensor = f"tensor<{extent}x{extent}x2xf64>"
            constant = _value(lines, f'arith.constant dense<"0x{data}"> : {tensor}')
            attributes = f"dimensions = array<i64: {extent}>, targets = array<i64: {mode}>"
            leaves[key] = _value(
                lines, f"qop.matrix_leaf({constant}) {{{attributes}}} : {tensor} -> !qop.handler"
            )
        matrices.append(leaves[key])
    return _value(lines, f"qop.make_product({scalar}, {', '.join(matrices)}) : !qop.product")


def operator_qop(operator_program, *, mixed: bool) -> str:
    """Write the native operator tuple as QOp without deriving terms again."""
    dims, hamiltonian, collapse, start, end, steps, integrator = operator_program
    extents = ", ".join(map(str, dims))
    attributes = [
        f"qop.mode_extents = array<i64: {extents}>",
        f"qop.qudit_count = {len(dims)} : i64",
        f"qop.t_start = {start:.17e} : f64",
        f"qop.t_end = {end:.17e} : f64",
        f"qop.step_count = {steps} : i64",
        f"qop.integrator = {json.dumps(integrator)}",
    ]
    if mixed:
        attributes.append("qop.mixed_state")
    lines = [f"module attributes {{{', '.join(attributes)}}} {{", "  func.func @main() {"]
    leaves = {}
    terms = [_product(lines, leaves, term) for term in hamiltonian]
    h = _value(lines, f"qop.make_sum({', '.join(terms)}) : !qop.op")
    # The CPU operator tuple treats each collapse term as a separate channel.
    channels = [
        _value(lines, f"qop.make_sum({_product(lines, leaves, term)}) : !qop.op")
        for term in collapse
    ]
    generator = _value(lines, f"qop.lindblad({h}, {', '.join(channels)}) : !qop.super_op")
    lines.extend((f"    qop.evolve {generator} : !qop.super_op", "    return", "  }", "}"))
    return "\n".join(lines) + "\n"
