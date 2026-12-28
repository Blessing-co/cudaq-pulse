# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the rebased nightly fixes and package newly verified export fixtures."""

import json
import os
import re
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

GOLDENS = Path("tests/export_v2/golden")
REGRESSIONS = (
    "tests/test_line_output_limits.py::"
    "test_a_kept_loop_that_changes_its_tone_is_checked_as_walking_every_round",
    "tests/test_region_scheduling.py::test_retained_loop_schedules_like_its_unrolling",
    "tests/test_kept_loops_permuting_lines.py::"
    "test_kept_gives_the_events_written_out[rcp-limits3-rotation_of_three_after_a_hold]",
)
EXPORT_CASES = (
    *(
        "tests/test_system.py::"
        f"test_lower_refuses_a_loop_exactly_where_version_2_writes_a_phase_null[{index}]"
        for index in (2, 3, 7, 10, 11, 14, 15, 16, 20, 21, 23)
    ),
    *(
        "tests/test_rcp_start_after_rolled_nest.py::"
        f"test_a_generated_kernel_starts_each_drive_where_every_reader_says[k1030-one-1e+06-1-{policy}]"
        for policy in ("alap", "alap_rcp")
    ),
)
GOLDEN_NAME = re.compile(r"[a-f0-9]{64}\.json(?:\.gz)?\Z")
TAR_LIMIT = 8 * 1024 * 1024
MAX_PARTS = 8


def run_cases(report, cases, *options):
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "--level=3",
        "-m",
        "not gpu",
        f"--junitxml={report}",
        *options,
        *cases,
    ]
    result = subprocess.run(command, check=False)
    if result.returncode not in (0, 1) or not report.is_file():
        raise SystemExit(f"pytest did not complete normally ({result.returncode}): {report.name}")
    tests = ET.parse(report).findall(".//testcase")
    if any(test.find("skipped") is not None or test.find("error") is not None for test in tests):
        raise SystemExit(f"Unexpected skip, xfail, or error in {report.name}")
    failures = [
        failure.attrib.get("message", "") for test in tests for failure in test.findall("failure")
    ]
    if bool(failures) != bool(result.returncode):
        raise SystemExit(f"Unexpected result in {report.name}")
    return tests, failures


def require_success(report, cases, expected_count, *options):
    tests, failures = run_cases(report, cases, *options)
    if failures or len(tests) != expected_count:
        raise SystemExit(f"Expected {expected_count} passing tests in {report.name}")


def missing_goldens(failures, directory):
    prefix = f"AssertionError: missing format /2 golden {directory}/"
    names = set()
    for failure in failures:
        name = failure.removeprefix(prefix)
        if failure == name or not GOLDEN_NAME.fullmatch(name):
            raise SystemExit(
                f"Export comparison failed for a reason other than a missing golden: {failure}"
            )
        names.add(name)
    return names


def package(output, verified):
    if not verified:
        return
    manifest = output / "verified-additions.json"
    manifest.write_text(json.dumps(sorted(verified), indent=2) + "\n", encoding="utf-8")
    files = [(manifest, manifest.name)]
    for name, source in sorted(verified.items()):
        target = GOLDENS / name
        if target.exists() or target.is_symlink():
            raise SystemExit(f"Refusing to replace an existing fixture: {target}")
        if source.is_dir():
            files.extend((part, str(target / part.name)) for part in sorted(source.iterdir()))
        else:
            files.append((source, str(target)))

    groups = [[]]
    used = tarfile.RECORDSIZE
    for file, target in files:
        size = ((file.stat().st_size + 511) // 512 + 1) * 512
        if size + tarfile.RECORDSIZE > TAR_LIMIT:
            raise SystemExit(f"Fixture member is too large: {file}")
        if used + size > TAR_LIMIT:
            groups.append([])
            used = tarfile.RECORDSIZE
        groups[-1].append((file, target))
        used += size
    if len(groups) > MAX_PARTS:
        raise SystemExit(f"Expected at most {MAX_PARTS} artifact parts, got {len(groups)}")
    for index, group in enumerate(groups, 1):
        destination = output / f"part-{index}.tar"
        with tarfile.open(destination, "w", format=tarfile.USTAR_FORMAT) as archive:
            for file, target in group:
                archive.add(file, arcname=target, recursive=False)
        if destination.stat().st_size > TAR_LIMIT:
            raise SystemExit(f"Artifact is too large: {destination}")


def main():
    output = Path(os.environ["RUNNER_TEMP"]).resolve() / "nightly-rebase-check"
    output.mkdir()
    require_success(output / "regressions.xml", REGRESSIONS, 6, "--hypothesis-seed=1518")

    compare = output / "compare"
    compare.mkdir()
    for existing in GOLDENS.iterdir():
        (compare / existing.name).symlink_to(existing.resolve())
    record = output / "python-reference"
    recorded = False
    added = {}
    export_options = ("-p", "tests.export_v2.plugin")
    compared_names = output / "compared-names.txt"
    for attempt in range(8):
        cases, failures = run_cases(
            output / f"compare-{attempt}.xml",
            EXPORT_CASES,
            *export_options,
            "--export-v2-mode=compare",
            f"--export-v2-goldens={compare}",
            f"--export-v2-report={compared_names}",
        )
        if len(cases) != len(EXPORT_CASES):
            raise SystemExit("The export case count changed")
        if not failures:
            verified = set(compared_names.read_text(encoding="utf-8").splitlines())
            if not verified or not added.keys() <= verified:
                raise SystemExit("The successful compare did not exercise all candidate fixtures")
            if subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=all", "--", str(GOLDENS)],
                text=True,
            ):
                raise SystemExit("The tracked golden directory changed")
            package(output, added)
            print(f"Verified {len(added)} new export fixtures across {len(cases)} cases")
            return

        names = missing_goldens(failures, compare)
        if not recorded:
            require_success(
                output / "record.xml",
                EXPORT_CASES,
                len(EXPORT_CASES),
                *export_options,
                "--export-v2-mode=record",
                f"--export-v2-goldens={record}",
            )
            recorded = True
        for name in sorted(names):
            original = GOLDENS / name
            alias = compare / name
            reference = record / name
            if original.exists() or original.is_symlink() or alias.exists() or alias.is_symlink():
                raise SystemExit(f"Refusing to replace an existing fixture: {name}")
            if not reference.exists() or reference.is_symlink():
                raise SystemExit(f"Python replay did not record {name}")
            alias.symlink_to(reference)
            added[name] = reference
    raise SystemExit("The export comparison did not finish within eight passes")


if __name__ == "__main__":
    main()
