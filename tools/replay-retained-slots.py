# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from cudaq_pulse._native import _cudaq_pulse_native as native

fixture, output = map(Path, sys.argv[1:3])
mode, policy, form = sys.argv[3:]
module = native.MLIRPipeline().parse_to_module(fixture.read_text(encoding="utf-8"))
if form == "written":
    module.run_passes(["pulse-unroll-classical-loops"])
report = {"mode": mode, "policy": policy, "form": form}
try:
    module.schedule(policy)
except RuntimeError as error:
    report["error"] = str(error).splitlines()[:2]
    if "holds 3 requests at once at 144, more than its 2 slots" not in str(error):
        raise
else:
    events = sorted(module.events())
    report["counts"] = dict(Counter(event[0] for event in events))
    report["duration"] = max(start + width for _, _, _, start, width in events)
    report["events_sha256"] = hashlib.sha256(
        json.dumps(events, separators=(",", ":")).encode()
    ).hexdigest()
    if report["counts"] != {"answer": 800, "drive": 800, "readout": 900, "submit": 800}:
        raise ValueError(report)
output.with_suffix(".mlir").write_text(module.print(), encoding="utf-8")
output.with_suffix(".json").write_text(
    json.dumps(report, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(report, sort_keys=True))
