# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from pathlib import Path
import re
import sys


ROOT = Path(__file__).parent
RAW = "callgrind.compile.compile_kept_retunes.out"
POSITION = re.compile(r"^(?:[+-]?\d+|\*)\s+(\d+)")
SYMBOL = re.compile(r"^\((\d+)\)(?: (.+))?$")


def normalize(text):
    text = re.sub(r"::h[0-9a-f]{16}(?=\b)", "", text)
    if "/target/release/build/cudaq-pulse-bench/" in text and "/out/instructions" in text:
        return "Rust benchmark"
    if re.search(r"/libcudaq_pulse_c\.so(?:\.[0-9]+)*$", text):
        return "CUDA-Q Pulse C library"
    return "<unresolved>" if re.fullmatch(r"0x[0-9a-f]+", text) else text


def profile(path):
    names = {"ob": {}, "fl": {}, "fn": {}}
    symbols, objects, calls, counts = Counter(), Counter(), Counter(), Counter()
    object_name = function = callee = "???"
    pending = None
    summary = None

    for line in path.read_text().splitlines():
        if line.startswith("summary:"):
            summary = int(line.split()[1])
        match = POSITION.match(line)
        if match:
            instructions = int(match[1])
            if pending is None:
                symbols[object_name, function] += instructions
                objects[object_name] += instructions
            else:
                edge, count = pending
                calls[edge] += instructions
                counts[edge] += count
                pending = None
            continue
        key, sep, value = line.partition("=")
        if not sep:
            continue
        if key == "calls":
            pending = ((object_name, function, callee), int(value.split()[0]))
            continue
        category = key.removeprefix("c")
        if category not in names:
            continue
        token = SYMBOL.fullmatch(value)
        if token:
            ident, description = token.groups()
            if description is not None:
                names[category][ident] = description
            value = names[category][ident]
        value = normalize(value)
        if key == "ob":
            object_name = value
        elif key == "fn":
            function = value
        elif key == "cfn":
            callee = value

    assert sum(symbols.values()) == summary, (path, sum(symbols.values()), summary)
    return summary, (objects, symbols, calls, counts)


def changes(old, new, count):
    delta = {key: new[key] - old[key] for key in old.keys() | new.keys()}
    for key, change in sorted(delta.items(), key=lambda x: abs(x[1]), reverse=True)[:count]:
        print(f"{change:>+9,d} {old[key]:>9,d} -> {new[key]:>9,d}  {str(key)[:235]}")


if __name__ == "__main__":
    names = sys.argv[1:] or ["baseline", "staging"]
    baseline, old = profile(ROOT / names[0] / RAW)
    staging, new = profile(ROOT / names[1] / RAW)
    print(f"{baseline:,} -> {staging:,} ({staging - baseline:+,})")
    for label, a, b, limit in zip(("Objects", "Exclusive functions", "Inclusive call edges"), old, new, (12, 24, 15)):
        print(f"\n{label}")
        changes(a, b, limit)
    print("\nDenseMap probe costs and calls by callee")
    keys = {key[-1] for key in old[1].keys() | new[1].keys() if "ValueTimeKey" in key[-1]}
    for callee in sorted(keys):
        before = sum(count for key, count in old[3].items() if key[-1] == callee)
        after = sum(count for key, count in new[3].items() if key[-1] == callee)
        a = old[1]["CUDA-Q Pulse C library", callee]
        b = new[1]["CUDA-Q Pulse C library", callee]
        if before or after or a or b:
            m = re.search(r"::(\w+)(?:<[^<]*>)?\(", callee[callee.rfind(" >") :])
            name = m[1] if m else callee[-150:]
            print(f"{b-a:>+7,d} Ir  {before:>6,d} -> {after:>6,d} calls  {name}")
