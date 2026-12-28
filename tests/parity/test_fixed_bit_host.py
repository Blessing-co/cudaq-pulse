# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import wire
from cudaq_pulse.classical._infer import InferenceError, infer_lengths


@pulse.classical.function(max_latency_ns=20)
def expand_bits(bits: pulse.Length[pulse.Bits, 3]) -> pulse.Length[pulse.Bits, 9]:
    a, b, c = bits
    return [b, a, c, a, c, b, b, c, a]


def dependent_result(bits: pulse.Bits) -> pulse.Bits:
    if bits[0]:
        return bits
    return bits[1:]


@pulse.classical.function(max_latency_ns=20)
def fixed_result(bits: pulse.Length[pulse.Bits, 4]) -> pulse.Length[pulse.Bits, 4]:
    if bits[0]:
        return bits
    return [*bits[1:], 0]


def test_fixed_width_recovers_a_value_dependent_result():
    with pytest.raises(InferenceError, match="different lengths"):
        infer_lengths(
            dependent_result,
            "dependent_result",
            ("bits",),
            {"bits": 4},
            [(0, "Bits")],
            1,
            bits=frozenset({"bits"}),
        )
    declared = pulse.classical(dependent_result, max_latency_ns=20)
    with pytest.raises(pulse.CompilationError, match="different lengths") as raised:
        declared.specialize(bits=4)
    assert raised.value.code == "wrong_argument"
    assert fixed_result.results[0].count == 4
    assert fixed_result.submit([1, 0, 1, 1]).result() == [1, 0, 1, 1]
    assert fixed_result.submit([0, 1, 0, 1]).result() == [1, 0, 1, 0]


def test_fixed_bit_host_matches_wire_fixture():
    fixture_path = Path(__file__).with_name("fixed_bit_host.json")
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    sent = wire.encode_request(expand_bits, [fixture["argument"]], request_id=17, timestamp=23)
    assert list(sent) == fixture["request"]
    request, timestamp, arguments = wire.decode_request(expand_bits, sent)

    pending = expand_bits.submit(*arguments)
    assert pending.done()
    assert pending.result() == fixture["answer"]
    response = wire.encode_answer(expand_bits, pending.result(), request, timestamp)
    assert list(response) == fixture["response"]

    with pytest.raises(
        pulse.InvalidValueError,
        match=r"returned 8 bits; its result is pulse\.Length\[pulse\.Bits, 9\]",
    ):
        wire.encode_answer(expand_bits, pending.result()[:-1], request, timestamp)
