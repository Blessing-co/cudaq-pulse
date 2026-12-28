# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from cudaq_pulse._native import _cudaq_pulse_native as native

source = Path(sys.argv[1]).read_text(encoding="utf-8")
mode = sys.argv[2]
for policy in ("alap", "alap_rcp"):
    written = native.MLIRPipeline().parse_to_module(source)
    written.run_passes(["pulse-unroll-classical-loops"])
    written.schedule(policy)
    expected = sorted(written.events())
    print(
        json.dumps(
            {
                "policy": policy,
                "fixture": Path(sys.argv[1]).name,
                "counts": dict(Counter(event[0] for event in expected)),
                "duration": max(start + width for _, _, _, start, width in expected),
                "events_sha256": hashlib.sha256(
                    json.dumps(expected, separators=(",", ":")).encode()
                ).hexdigest(),
            },
            sort_keys=True,
        )
    )
    kept = native.MLIRPipeline().parse_to_module(source)
    try:
        kept.schedule(policy)
    except RuntimeError as error:
        if mode != "baseline" or "holds 3 requests at once" not in str(error):
            raise
        print(str(error).splitlines()[1])
    else:
        observed = sorted(kept.events())
        if observed != expected:
            raise ValueError(f"{policy} disagrees with the written-out schedule")
        print(f"{policy} kept timing matches the written-out timing")
