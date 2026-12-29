// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";

export async function smokeBrowserTour({ url, openWorkspace, evaluate, until, page }) {
  const source = new URL(url);
  source.searchParams.set("workspace", "neutral-atoms");
  source.hash = "/";
  await openWorkspace(source.href);
  await until(() => evaluate('Boolean(document.querySelector(".pl-context"))'), "the Neutral Atoms workspace for the tour");
  await evaluate('localStorage.removeItem("cudaq-pulse:workspace-tour:v1")');
  await page("Page.reload");

  const click = (area, label) => until(() => evaluate(`(() => {
    const button = [...document.querySelectorAll(${JSON.stringify(area + " button")})]
      .find(button => button.textContent.trim() === ${JSON.stringify(label)} && !button.disabled && button.getClientRects().length);
    if (!button) return false;
    button.click();
    return true;
  })()`), `the ${label} button`);

  await click(".pl-tour-invitation", "Take the tour");
  const tour = "dialog.pl-tour[open]";
  const step = (title, route) => until(() => evaluate(`(() => {
    const dialog = document.querySelector(${JSON.stringify(tour)});
    const heading = dialog?.querySelector("h2");
    return heading?.textContent === ${JSON.stringify(title)} && document.activeElement === heading &&
      location.hash.slice(1).split(/[?#]/)[0] === ${JSON.stringify(route)} &&
      Boolean(dialog.querySelector(".pl-tour__highlight")?.getBoundingClientRect().width);
  })()`), `the highlighted ${title} step`);
  await step("Choose a workspace", "/");
  await click(tour, "Next");
  await step("Inspect the quantum device", "/device");
  await click(tour, "Next");
  await step("Wire the control system", "/device");
  assert(await evaluate('location.hash.includes("category=control-system")'));
  await click(tour, "Back");
  await step("Inspect the quantum device", "/device");
  for (const [title, route] of [
    ["Wire the control system", "/device"], ["Calibrate a qudit", "/calibration"],
    ["Compile a pulse program", "/"], ["Run and inspect results", "/run"], ["Find your next experiment", "/run"],
  ]) {
    await click(tour, "Next");
    await step(title, route);
  }
  await click(tour, "Finish tour");
  await until(() => evaluate(`location.href === ${JSON.stringify(source.href)} &&
    document.activeElement?.getAttribute("aria-label") === "Settings" &&
    !document.querySelector("dialog.pl-tour[open]")`), "the tour restoring the original workspace view and focus");
  assert.equal(await evaluate('localStorage.getItem("cudaq-pulse:workspace-tour:v1")'), "seen");

  await evaluate('document.querySelector(".pl-topbar [aria-label=Settings]").click()');
  await click("dialog#pulse-settings[open]", "Start guided tour");
  await step("Choose a workspace", "/");
  await click(tour, "Learn more");
  await until(() => evaluate(`!document.querySelector("dialog.pl-tour[open]") &&
    [...document.querySelectorAll("dialog[open] h2")].some(heading => /workspace/i.test(heading.textContent))`),
  "the contextual Workspace Learn panel opened from the tour");
  console.log("Chrome verified the seven-step guided tour, live highlights, back/finish navigation, focus restoration, and contextual Learn.");
}
