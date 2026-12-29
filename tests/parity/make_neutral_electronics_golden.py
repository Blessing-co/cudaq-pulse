# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the atom-row electronics example and its compile target."""

import contextlib
import io
import json
import runpy
from pathlib import Path

from cudaq_pulse._target import export

ROOT = Path(__file__).resolve().parents[2]


def fixtures():
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        example = runpy.run_path(str(ROOT / "examples/neutral_atom/control_electronics.py"))
    system = example["system"]
    target = export(system, system.control_system)
    transcript = (
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
        "All rights reserved.\n"
        "# SPDX-License-Identifier: Apache-2.0\n\n" + output.getvalue()
    )
    return {
        "examples/rust/targets/neutral_atom_control_electronics.json": target,
        "tests/parity/neutral_atom_control_electronics.txt": transcript,
    }


if __name__ == "__main__":
    for filename, value in fixtures().items():
        content = value
        if not isinstance(value, str):
            content = json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n"
        (ROOT / filename).write_text(content)
