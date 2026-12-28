# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import wire
from cudaq_pulse.classical._infer import InferenceError, _GiveUpError, _NoLengthError, infer_lengths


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


def shift_register(bits: pulse.Bits) -> pulse.Bits:
    """Return the newest bit and the bit nine positions behind it."""
    b0 = b1 = b2 = b3 = b4 = b5 = b6 = b7 = b8 = b9 = 0
    for bit in bits:
        b9 = b8
        b8 = b7
        b7 = b6
        b6 = b5
        b5 = b4
        b4 = b3
        b3 = b2
        b2 = b1
        b1 = b0
        b0 = bit
    return [b0, b9]


@pulse.classical.function(max_latency_ns=20)
def fixed_shift_register(bits: pulse.Bits) -> pulse.Length[pulse.Bits, 2]:
    return shift_register(bits)


def variable_runtime_prefix(count: int) -> pulse.Bits:
    return [1] * count


@pulse.classical.function(max_latency_ns=20)
def fixed_runtime_prefix(count: int) -> pulse.Length[pulse.Bits, 4]:
    return [int(index < count) for index in range(4)]


@pulse.classical.function(max_latency_ns=20)
def fixed_runtime_values(count: int) -> pulse.Length[list[int], 4]:
    return [count + index for index in range(4)]


def test_runtime_integer_requires_a_fixed_result_length():
    saw_no_length = False

    def trace(_frame, event, arg):
        nonlocal saw_no_length
        if event == "exception" and arg[0] is _NoLengthError:
            saw_no_length = True
        return trace

    description = r"`count` is a number parameter, known only when the function runs"
    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        with pytest.raises(InferenceError, match=description):
            infer_lengths(
                variable_runtime_prefix, "variable_runtime_prefix", ("count",), {}, [(0, "Bits")], 1
            )
    finally:
        sys.settrace(previous)
    assert saw_no_length

    declared = pulse.classical(variable_runtime_prefix, max_latency_ns=20)
    with pytest.raises(pulse.InvalidTypeError, match=description):
        declared.specialize()


def test_fixed_runtime_callbacks_match_wire_fixture():
    fixture_path = Path(__file__).with_name("fixed_length_host.json")
    cases = json.loads(fixture_path.read_text(encoding="utf-8"))
    for case in cases:
        for function, expected in [
            (fixed_runtime_prefix, case["bits"]),
            (fixed_runtime_values, case["integers"]),
        ]:
            assert function.results[0].count == 4
            packet = wire.encode_request(function, [case["count"]], request_id=17, timestamp=23)
            assert list(packet) == expected["request"]
            request, timestamp, arguments = wire.decode_request(function, packet)
            answer = function.submit(*arguments)
            assert answer.done()
            assert answer.result() == expected["answer"]
            response = wire.encode_answer(function, answer.result(), request, timestamp)
            assert list(response) == expected["response"]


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


def test_fixed_width_recovers_when_inference_cannot_follow_the_loop():
    path = Path(__file__).with_name("fixtures") / "classical_fixed_shift_register.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    inferred = pulse.classical(shift_register, max_latency_ns=20)
    with pytest.raises(
        pulse.CompilationError, match="compiler can't follow its control flow"
    ) as error:
        inferred.specialize(bits=12)
    assert error.value.code == "wrong_argument"
    cause = error.value.__context__
    while cause is not None and type(cause) is not _GiveUpError:
        cause = cause.__context__
    assert type(cause) is _GiveUpError

    fixed = fixed_shift_register.specialize(bits=12)
    assert fixed.name == fixture["name"]
    assert fixed.args[0].count == 12
    assert fixed.results[0].count == 2
    for case in fixture["cases"]:
        sent = wire.encode_request(fixed, [case["input"]], request_id=7, timestamp=11)
        assert list(sent) == case["request"]
        request_id, timestamp, arguments = wire.decode_request(fixed, sent)
        answer = fixed.submit(*arguments).result()
        assert answer == case["answer"]
        assert list(wire.encode_answer(fixed, answer, request_id, timestamp)) == case["response"]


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
