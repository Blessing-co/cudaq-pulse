// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { PackedMlirInput } from "./buildPackedMlir";

export interface EngineRequest {
  action: "compile" | "run";
  source: string;
  entry: string;
  target?: string;
  shots?: number;
  options: Record<string, unknown>;
  points: Array<Record<string, unknown>>;
}

export interface EnginePoint {
  point?: Record<string, unknown>;
  metrics?: Record<string, unknown>;
  schedule?: Record<string, unknown>;
  artifacts?: Record<string, string>;
}

interface EngineResponse extends EnginePoint {
  ok: boolean;
  error?: string | { message?: string };
  message?: string;
  results?: EnginePoint[];
  mlir?: string;
}

type EngineJob = { request: EngineRequest } | { packed: PackedMlirInput } | { warm: true };
const runtimeBase = () => new URL(import.meta.env.BASE_URL, location.href).href;
const workerIdleMs = 30_000;
let idleWorker: { base: string; worker: Worker; timer: ReturnType<typeof setTimeout> } | undefined;
const compiledModules = new Map<string, WebAssembly.Module>();

function takeWorker(base: string) {
  if (idleWorker) {
    const idle = idleWorker;
    idleWorker = undefined;
    clearTimeout(idle.timer);
    if (idle.base === base) return idle.worker;
    idle.worker.terminate();
  }
  return new Worker(new URL("./engine.worker.ts", import.meta.url), { type: "module" });
}

function keepWorker(base: string, worker: Worker) {
  // Keep at most one idle instance and give each active request its own worker.
  if (idleWorker) {
    worker.terminate();
    return;
  }
  function expire() {
    if (idleWorker?.worker !== worker) return;
    clearTimeout(idleWorker.timer);
    idleWorker = undefined;
    worker.terminate();
  }
  worker.onerror = expire;
  worker.onmessageerror = expire;
  idleWorker = { base, worker, timer: setTimeout(expire, workerIdleMs) };
}

async function runJob<T>(
  job: EngineJob,
  signal: AbortSignal,
  read: (response: EngineResponse) => T,
  progress?: (completed: number) => void,
): Promise<T> {
  if (signal.aborted) throw signal.reason;
  return new Promise((resolve, reject) => {
    const base = runtimeBase();
    const worker = takeWorker(base);
    function close() {
      signal.removeEventListener("abort", abort);
      worker.onmessage = null;
      worker.onerror = null;
      worker.onmessageerror = null;
    }
    function fail(reason: unknown) {
      close();
      worker.terminate();
      reject(reason);
    }
    function abort() { fail(signal.reason); }
    signal.addEventListener("abort", abort, { once: true });
    worker.onmessage = ({ data }: MessageEvent<EngineResponse | { progress: number } | { wasmModule: WebAssembly.Module }>) => {
      if (data && "wasmModule" in data) {
        if (data.wasmModule) compiledModules.set(base, data.wasmModule);
        return;
      }
      if (data && "progress" in data) { progress?.(data.progress); return; }
      if (!data?.ok) {
        const reason = typeof data?.error === "string" ? data.error : data?.error?.message;
        fail(new Error(reason || data?.message || "The Pulse WebAssembly runtime failed."));
      } else {
        try {
          const result = read(data);
          close();
          keepWorker(base, worker);
          resolve(result);
        } catch (reason) {
          fail(reason);
        }
      }
    };
    worker.onerror = event => fail(new Error(event.message || "The Pulse WebAssembly worker could not start."));
    worker.onmessageerror = () => fail(new Error("The Pulse WebAssembly worker returned an unreadable result."));
    try {
      const wasmModule = compiledModules.get(base);
      worker.postMessage(wasmModule ? { base, wasmModule, ...job } : { base, ...job });
    } catch (reason) {
      fail(reason);
    }
  });
}

export function runEngine(request: EngineRequest, signal: AbortSignal, progress?: (completed: number) => void) {
  return runJob({ request }, signal, data => data.results ?? [data], progress);
}

export async function warmEngine(signal: AbortSignal) {
  if (idleWorker?.base !== runtimeBase()) await runJob({ warm: true }, signal, () => undefined);
}

export function decodePackedMlir(packed: PackedMlirInput, signal: AbortSignal) {
  return runJob({ packed }, signal, data => {
    if (typeof data.mlir !== "string") throw new Error("The browser Pulse runtime returned no packed MLIR.");
    return data.mlir;
  });
}
