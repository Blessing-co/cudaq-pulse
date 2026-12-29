// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterAll, beforeAll, expect, it } from "vitest";
import { useExperimentStore } from "../../stores/experimentStore";
import LearnButton from "./LearnButton";
import LearnPanel from "./LearnPanel";

const dialog = HTMLDialogElement.prototype;
const originalModal = dialog.showModal;
const originalClose = dialog.close;
const originalScroll = HTMLElement.prototype.scrollTo;

beforeAll(() => {
  dialog.showModal = function () { this.open = true; };
  dialog.close = function () { this.open = false; };
  HTMLElement.prototype.scrollTo = function () {};
});

afterAll(() => {
  dialog.showModal = originalModal;
  dialog.close = originalClose;
  HTMLElement.prototype.scrollTo = originalScroll;
});

function CompilerLearn() {
  const topic = useExperimentStore(state => state.learnPanelTopic);
  return <>
    <LearnButton topic="pulse_lab_compiler" compact />
    {topic && <LearnPanel />}
  </>;
}

it("opens individual workflow topics and restores focus when returning to the workspace", () => {
  render(<CompilerLearn />);
  const opener = screen.getByRole("button", { name: "Learn about Compiler source and artifacts" });
  fireEvent.click(opener);
  const overview = screen.getByRole("dialog", { name: "Compiler source and artifacts" });
  fireEvent.click(within(overview).getByRole("button", { name: "Choose a compiler output" }));

  const artifactTopic = screen.getByRole("dialog", { name: "Choose a compiler output" });
  expect(within(artifactTopic).getByRole("heading", { level: 2 })).toHaveFocus();
  expect(within(artifactTopic).getByText("Captured Pulse MLIR")).toBeVisible();
  expect(within(artifactTopic).getByText("Schedule trace")).toBeVisible();
  fireEvent.click(within(artifactTopic).getByRole("button", { name: "Follow code links and source locations" }));

  const codeLinks = screen.getByRole("dialog", { name: "Follow code links and source locations" });
  expect(within(codeLinks).getByText("Source line")).toBeVisible();
  fireEvent.click(within(codeLinks).getByRole("button", { name: "Back to Choose a compiler output" }));
  fireEvent.click(screen.getByRole("button", { name: "Back to Compiler source and artifacts" }));
  expect(within(screen.getByRole("dialog")).getByRole("heading", { name: "Compiler source and artifacts" })).toHaveFocus();

  fireEvent.click(screen.getByRole("button", { name: "Close learn panel" }));
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  expect(opener).toHaveFocus();
});
