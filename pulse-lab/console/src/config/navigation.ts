import type { IconName } from "../design/icons";

export const NAV_TABS: Array<{ label: string; to: string; icon: IconName; hint: string }> = [
  { label: "Compiler", to: "/", icon: "compiler", hint: "Edit source, build pulses, compile" },
  { label: "Device", to: "/device", icon: "device", hint: "Topology, electronics, adapters" },
  { label: "Run", to: "/run", icon: "run", hint: "Execute and inspect recorded runs" },
  { label: "Calibration", to: "/calibration", icon: "calibration", hint: "Sweeps, heatmaps, fits, revisions" },
  { label: "QEC", to: "/qec", icon: "qec", hint: "Detector rounds and decoder health" },
];

export function workspaceRecipeSearch(to: string, recipe: string) {
  return recipe && to !== "/" && to !== "/qec" ? new URLSearchParams({ recipe }).toString() : "";
}

export const SECTION_NAV: Record<string, Array<{ id: string; label: string }>> = {
  "/device": [
    { id: "target", label: "Target" },
    { id: "topology", label: "Topology" },
    { id: "resources", label: "Control resources" },
    { id: "control-composition", label: "Control electronics" },
    { id: "adapters", label: "Adapters" },
  ],
  "/run": [
    { id: "run", label: "Execute" },
    { id: "recorded-run", label: "Recorded runs" },
    { id: "measurements", label: "Readout" },
    { id: "pulse-timeline", label: "Pulse Timeline" },
    { id: "core", label: "Artifacts" },
  ],
  "/calibration": [
    { id: "calibration-database", label: "Qubit database" },
    { id: "builder", label: "Sweep builder" },
    { id: "heatmap", label: "Results" },
    { id: "optimizer", label: "Fits" },
    { id: "archive", label: "Calibration revisions" },
    { id: "queue", label: "Sweep history" },
  ],
  "/qec": [
    { id: "decoder", label: "Decoder health" },
    { id: "detector-simulation", label: "Memory simulation" },
    { id: "detector-examples", label: "Detector examples" },
    { id: "telemetry", label: "Telemetry" },
    { id: "decoder-artifacts", label: "Artifacts" },
  ],
};
