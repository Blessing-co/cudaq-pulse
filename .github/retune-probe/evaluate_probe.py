# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import runpy
import sys


def main() -> int:
    reports, baseline, candidate, frozen, frozen_commit = sys.argv[1:]
    reports = Path(reports)
    gate = runpy.run_path("tools/perf-gate-rust.py")
    before = gate["read_artifact"](reports / "baseline", baseline)
    after = gate["read_artifact"](reports / "candidate", candidate)
    reference = gate["read_artifact"](Path(frozen), frozen_commit)
    if (before.rustc, before.valgrind, before.cpu) != (after.rustc, after.valgrind, after.cpu):
        raise SystemExit("The A/B captures did not use one host and toolchain")
    if (reference.rustc, reference.valgrind) != (after.rustc, after.valgrind):
        raise SystemExit("The frozen baseline used a different toolchain")

    cases = {name for name in reference.cases if name.startswith("compile_kept_")}
    if not cases or not reference.cases.keys() <= before.cases.keys():
        raise SystemExit("The baseline replay omitted a frozen benchmark")
    if before.cases.keys() != after.cases.keys():
        raise SystemExit("The A/B replays captured different benchmarks")
    limit = gate["regression_limit"]("0.4")
    failed = False
    print("| Case | Frozen Ir | Staging Ir | Candidate Ir | A/B delta | Frozen delta |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name in sorted(cases):
        frozen_case = reference.cases[name]
        a, b = before.cases[name], after.cases[name]
        if len({frozen_case.module, a.module, b.module}) != 1:
            raise SystemExit(f"{name} changed benchmark identity")
        delta = b.instructions - frozen_case.instructions
        failed |= delta * 100 > limit * frozen_case.instructions
        print(
            f"| {name} | {frozen_case.instructions:,} | {a.instructions:,} | {b.instructions:,} | "
            f"{b.instructions - a.instructions:+,} | {delta / frozen_case.instructions:+.4%} |"
        )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
