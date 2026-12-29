# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python locations while the SDK traces its ordinary packed program."""

import json
import re
from array import array
from bisect import bisect_left

_LOCATED = {
    "pulse.get_drive_line",
    "pulse.get_readout_line",
    "pulse.drive",
    "pulse.probe",
    "pulse.readout",
    "pulse.acquire",
    "pulse.wait",
    "pulse.sync",
    "pulse.sync_move",
    "pulse.set_phase",
    "pulse.shift_phase",
    "pulse.set_frequency",
    "pulse.shift_frequency",
    "pulse.square",
    "pulse.gaussian",
    "pulse.drag",
    "pulse.cosine",
    "pulse.gaussian_square",
    "pulse.tanh_ramp",
    "pulse.custom_samples",
    "pulse.derivative",
    "pulse.scale",
    "pulse.add",
    "pulse.sub",
    "pulse.mul",
    "pulse.neg",
    "pulse.move",
    "scf.if",
    "scf.for",
}
_OPERATION = re.compile(
    r"^\s*(?:%[\w.$#-]+(?::\d+)?(?:\s*,\s*%[\w.$#-]+(?::\d+)?)*\s*=\s*)?"
    r"((?:pulse|scf|classical)\.[\w_]+)(?=\s|$)"
)


def source_recording_builder(source_path, on_buffer=None):
    from cudaq_pulse.kernel._emitter import tracing_frames
    from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder

    sources = source_path if isinstance(source_path, dict) else {source_path: source_path}

    class SourceRecordingBuilder(PackedIRBuilder):
        def __init__(self, **options):
            super().__init__(**options)
            self.pulse_lab_locations = []

        def emit(self, kind, operands=(), result_types=(), attrs=None):
            start = self.mark()
            results = super().emit(kind, operands, result_types, attrs)
            if kind in _LOCATED and self.mark() != start:
                self.record_location(start, kind)
            return results

        def is_set(self, measurement):
            start = self.mark()
            result = super().is_set(measurement)
            self.record_location(start, "pulse.is_set")
            return result

        def classical_submit(self, index, operands):
            start = self.mark()
            result = super().classical_submit(index, operands)
            self.record_location(start, "classical.submit")
            return result

        def classical_wait(self, index, future, dtypes, timeout_ns):
            start = self.mark()
            result = super().classical_wait(index, future, dtypes, timeout_ns)
            self.record_location(start, "classical.wait")
            return result

        def record_location(self, start, kind):
            # Use the actual instruction currently being traced. Keep rows
            # without locations so missing or synthesized sites cannot shift a link.
            location = None
            if frames := tracing_frames():
                program, instruction = frames[0]
                path, line, _, column, _ = program.location(instruction)
                if path in sources and line and column is not None:
                    location = {"path": sources[path], "line": line, "column": column + 1}
            self.pulse_lab_locations.append((start, {"operation": kind, "location": location}))

        def rollback(self, checkpoint):
            super().rollback(checkpoint)
            cursor = self.mark()
            while self.pulse_lab_locations and self.pulse_lab_locations[-1][0] >= cursor:
                self.pulse_lab_locations.pop()

        def get_buffer(self):
            words = super().get_buffer()
            if on_buffer:
                runs = self.splice_runs()
                if runs is None:
                    on_buffer(words, self.source_locations())
                elif runs:
                    # The SDK's outer get_buffer wrapper applies these same edits.
                    spliced = array("q")
                    for start, size, replacement in runs:
                        spliced += (
                            words[start : start + size] if replacement is None else replacement
                        )
                    on_buffer(spliced, self.source_locations(runs))
                else:
                    on_buffer(words, [])
            return words

        def splice_runs(self):
            if not getattr(self, "_splices", None):
                return None
            try:
                from cudaq_pulse.kernel._arm_lines import _runs

                return _runs(self, self.mark())
            except (ImportError, AttributeError, TypeError, ValueError, IndexError):
                # A different native SDK can still compile with its own tape.
                return []

        def source_locations(self, runs=None):
            if runs is None:
                runs = self.splice_runs()
            if runs is None:
                return [row for _, row in self.pulse_lab_locations]
            # Each retained original run names its old word indices. Deleted
            # allocs and replaced region terminators carry no authored site.
            starts = [word for word, _ in self.pulse_lab_locations]
            return [
                row
                for start, size, replacement in runs
                if replacement is None
                for _, row in self.pulse_lab_locations[
                    bisect_left(starts, start) : bisect_left(starts, start + size)
                ]
            ]

    return SourceRecordingBuilder


def annotated_python_mlir(text, recording):
    """Attach proven locations to the unscheduled module produced by the decoder."""
    kinds = {row["operation"] for row in recording}
    lines = text.split("\n")
    decoded = [
        (index, match[1])
        for index, line in enumerate(lines)
        if (match := _OPERATION.match(line)) and match[1] in kinds
    ]
    if [operation for _, operation in decoded] != [row["operation"] for row in recording]:
        return None
    linked = False
    for (index, _), row in zip(decoded, recording, strict=True):
        if location := row["location"]:
            line = lines[index]
            if row["operation"] in {"scf.if", "scf.for"} and line.rstrip().endswith("{"):
                indent = line[: len(line) - len(line.lstrip())]
                index = next(
                    (i for i in range(index + 1, len(lines)) if lines[i].rstrip() == indent + "}"),
                    None,
                )
                if index is None:
                    continue
            lines[index] += (
                f" loc({json.dumps(location['path'])}:{location['line']}:{location['column']})"
            )
            linked = True
    return "\n".join(lines) if linked else None
