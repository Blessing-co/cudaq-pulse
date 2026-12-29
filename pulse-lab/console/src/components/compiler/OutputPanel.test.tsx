// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { rpc } from "../../pulse/rpc";
import OutputPanel from "./OutputPanel";
import type { Run } from "./pulseCompiler";

vi.mock("@monaco-editor/react", () => ({ default: ({ value }: { value?: string }) => <pre data-testid="output-code">{value}</pre> }));
vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn(), scopedUrl: (path: string) => path }));

it("labels earlier output and opens its actual recorded point", () => {
  const run: Run = {
    id: "compiled", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    point_index: 0, schedule: { events: [] },
  };
  const onController = vi.fn();
  const props = {
    result: { run }, busy: false, error: "", source: "drive.py", saved: true, sourceText: "", fontSize: 12,
    snapshot: "", onJump: vi.fn(), onMappedLines: vi.fn(), onController, onSaveMlir: vi.fn(),
  };
  const { rerender } = render(<OutputPanel {...props} selectedPoint={0} />);
  expect(screen.getByRole("status")).toHaveTextContent("Compiled");
  rerender(<OutputPanel {...props} selectedPoint={4} />);
  expect(screen.getByRole("status")).toHaveTextContent("Earlier output · Point 1");
  expect(screen.getByText("Point 5 is selected. Compile it to update this output.")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Inspect recorded point 1" }));
  expect(onController).toHaveBeenCalledWith(run, 0);
});

it("opens the exact trace row when schedule metadata cannot distinguish two timed operations", async () => {
  const run: Run = {
    id: "ambiguous", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    schedule: { events: ["a", "b"].map(channel => ({
      operation: "drive", channel, start_ns: 0, duration_ns: 48, start_cycles: 0, duration_cycles: 48,
    })) },
    artifacts: { scheduled_mlir: {} },
  };
  const onLineFocus = vi.fn();
  vi.mocked(rpc).mockResolvedValueOnce({
    text: "pulse.drive %0 <{start_cycles = 0 : i64, duration_cycles = 48 : i64}>",
    encoding: "utf-8", downloadUrl: "",
  });
  render(<OutputPanel result={{ run }} busy={false} error="" source="drive.mlir" sourceText="" saved
    fontSize={12} snapshot="" onJump={vi.fn()} onMappedLines={vi.fn()} onLineFocus={onLineFocus}
    onController={vi.fn()} onSaveMlir={vi.fn()} />);
  await waitFor(() => expect(screen.getByTestId("output-code")).toHaveTextContent("pulse.drive"));
  fireEvent.click(screen.getByRole("button", { name: /Instruction 1 drive on b/ }));
  await waitFor(() => expect(screen.getByRole("combobox", { name: "Compiler output" })).toHaveValue("@trace"));
  expect(screen.getByTestId("output-code")).toHaveTextContent(/0 ns \+48 ns\s+b\s+drive/);
  expect(onLineFocus).toHaveBeenLastCalledWith(undefined, true);
});

it("waits for Scheduled MLIR when an instruction is selected while output loads", async () => {
  const run: Run = {
    id: "loading", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    schedule: { events: [{ operation: "drive", channel: "q0", start_ns: 0, duration_ns: 48, start_cycles: 0, duration_cycles: 48 }] },
    artifacts: { scheduled_mlir: {} },
  };
  const onLineFocus = vi.fn();
  vi.mocked(rpc).mockResolvedValueOnce({
    text: 'pulse.drive %0 <{start_cycles = 0 : i64, duration_cycles = 48 : i64}> loc("drive.mlir":3:5)',
    encoding: "utf-8", downloadUrl: "",
  });
  render(<OutputPanel result={{ run }} busy={false} error="" source="drive.mlir" sourceText="" saved
    fontSize={12} snapshot={run.id} onJump={vi.fn()} onMappedLines={vi.fn()} onLineFocus={onLineFocus}
    onController={vi.fn()} onSaveMlir={vi.fn()} />);
  fireEvent.click(screen.getByRole("button", { name: /Instruction 0 drive on q0/ }));
  await waitFor(() => expect(onLineFocus).toHaveBeenLastCalledWith({ line: 3, follow: true, outputLine: 1 }, true));
  expect(screen.getByRole("combobox", { name: "Compiler output" })).toHaveValue("scheduled_mlir");
});

it("hides Schedule JSON and lets users turn off mapped code highlights", async () => {
  const run: Run = {
    id: "linked", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    schedule: { events: [] }, artifacts: {
      scheduled_mlir: {}, schedule: { path: "schedule.json" }, archived_schedule: { path: "archive/schedule.json" },
    },
  };
  vi.mocked(rpc).mockResolvedValueOnce({
    text: 'pulse.drive %0 loc("drive.mlir":3:5)', encoding: "utf-8", downloadUrl: "",
  });
  const mapped = vi.fn();
  render(<OutputPanel result={{ run }} busy={false} error="" source="drive.mlir" sourceText="" saved
    fontSize={12} snapshot={run.id} onJump={vi.fn()} onMappedLines={mapped}
    onController={vi.fn()} onSaveMlir={vi.fn()} />);
  expect(screen.queryByRole("option", { name: "Schedule JSON" })).not.toBeInTheDocument();
  expect(screen.queryByRole("option", { name: "schedule.json" })).not.toBeInTheDocument();
  expect(screen.getByRole("option", { name: "Schedule trace" })).toBeInTheDocument();
  await waitFor(() => expect(mapped).toHaveBeenLastCalledWith([3]));
  const toggle = screen.getByRole("button", { name: "Code links" });
  expect(toggle).toHaveAttribute("aria-pressed", "true");
  fireEvent.click(toggle);
  expect(toggle).toHaveAttribute("aria-pressed", "false");
  expect(mapped).toHaveBeenLastCalledWith([]);
  expect(localStorage.getItem("pulse-console-code-links")).toBe("false");
  fireEvent.click(toggle);
  expect(mapped).toHaveBeenLastCalledWith([3]);
  localStorage.removeItem("pulse-console-code-links");
});

it("hides the legacy capture banner without hiding example comments or their source links", async () => {
  const digest = "a".repeat(64);
  vi.mocked(rpc).mockResolvedValueOnce({
    text: [
      `// Python source SHA-256 ${digest}`,
      `// Python device SHA-256 ${digest}`,
      `// Python import SHA-256 ${digest} "calibration.py"`,
      "// CUDA-Q Pulse Python capture, CPython 3.12.7 (Pyodide 0.27.7), packed schema 1.1",
      "// Drive the calibrated transition.",
      'pulse.drive %0 loc("drive.py":3:5)',
    ].join("\n"),
    encoding: "utf-8", downloadUrl: "",
  });
  const run: Run = {
    id: "legacy", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    artifacts: { captured_mlir: {} },
  };
  const mapped = vi.fn();
  render(<OutputPanel result={{ run }} busy={false} error="" source="drive.py" sourceText="" saved
    fontSize={12} snapshot={run.id} onJump={vi.fn()} onMappedLines={mapped}
    onController={vi.fn()} onSaveMlir={vi.fn()} />);
  await waitFor(() => expect(mapped).toHaveBeenLastCalledWith([3]));
  const editor = screen.getByTestId("output-code");
  expect(editor).toHaveTextContent("Drive the calibrated transition.");
  expect(editor).not.toHaveTextContent(/SHA-256|Pyodide/);
});
