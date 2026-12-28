// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import WorkspaceFiles from "./WorkspaceFiles";

it("groups old and new starter sources in Examples while preserving their exact paths", () => {
  const onOpen = vi.fn();
  render(<WorkspaceFiles starter="transmons" paths={[
    "routines/transmon-drive.rs", "examples/transmon-hahn-echo.py", "devices/target.json",
  ]} activePath="examples/transmon-hahn-echo.py" drafts={[]} onOpen={onOpen} onNew={vi.fn()} onClose={vi.fn()} />);
  expect(screen.getAllByRole("button", { name: "Examples" })).toHaveLength(1);
  expect(screen.queryByRole("heading", { name: "Experiments" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "routines" })).not.toBeInTheDocument();
  const python = screen.getByRole("button", { name: /Transmon Hahn echo.*\.py/ });
  const rust = screen.getByRole("button", { name: /Transmon Rabi amplitude sweep.*\.rs/ });
  expect(python.compareDocumentPosition(rust) & Node.DOCUMENT_POSITION_FOLLOWING).not.toBe(0);
  fireEvent.click(rust);
  expect(onOpen).toHaveBeenCalledWith("routines/transmon-drive.rs");
  fireEvent.change(screen.getByRole("searchbox", { name: "Filter workspace files" }), { target: { value: "hahn py" } });
  expect(python).toHaveAttribute("title", "examples/transmon-hahn-echo.py");
  expect(screen.queryByRole("button", { name: /Transmon Rabi amplitude sweep/ })).not.toBeInTheDocument();
});
