# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import wire


@pulse.classical.function(max_latency_ns=20)
def expand_bits(bits: pulse.Length[pulse.Bits, 3]) -> pulse.Length[pulse.Bits, 9]:
    a, b, c = bits
    return [b, a, c, a, c, b, b, c, a]


def test_fixed_bit_host_matches_wire_fixture():
    fixture_path = Path(__file__).with_name("fixed_bit_host.json")
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    sent = wire.encode_request(expand_bits, [fixture["argument"]], request_id=17, timestamp=23)
    assert list(sent) == fixture["request"]
    request, timestamp, arguments = wire.decode_request(expand_bits, sent)

    pending = expand_bits.submit(*arguments)
    assert pending.done()
    assert pending.result() == fixture["answer"]
    assert list(wire.encode_answer(expand_bits, pending.result(), request, timestamp)) == fixture[
        "response"
    ]

    with pytest.raises(
        pulse.InvalidValueError,
        match=r"returned 8 bits; its result is pulse\.Length\[pulse\.Bits, 9\]",
    ):
        wire.encode_answer(expand_bits, pending.result()[:-1], request, timestamp)
