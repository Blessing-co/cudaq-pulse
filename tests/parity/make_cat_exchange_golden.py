# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture complex two-photon exchange matrices for Rust parity."""

import json
from pathlib import Path

import numpy as np
from cudaq_pulse.quantum_systems.cat import two_photon_exchange

GOLDEN = Path(__file__).with_name("cat_exchange.json")


def fixture():
    a = np.array([[1j, 2 + 1j, 0], [0, -1, 3j], [1 - 2j, 0, 1]], dtype=np.complex128)
    b = np.array([[2j, 0, 0], [2, 1 - 1j, 1j], [0, -1j, 2]], dtype=np.complex128)

    def components(matrix):
        return [[value.real, value.imag] for value in matrix.ravel()]

    return [
        {
            "a": components(a),
            "b": components(buffer),
            # BLAS implementations can choose either sign for a zero component.
            "value": [
                [real + 0.0, imag + 0.0]
                for real, imag in components(two_photon_exchange(a, buffer))
            ],
        }
        for buffer in (b, b[:2])
    ]


if __name__ == "__main__":
    GOLDEN.write_text(
        json.dumps(fixture(), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )
