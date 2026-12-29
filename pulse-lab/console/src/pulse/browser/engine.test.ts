// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { decodePackedMlir, runEngine, warmEngine, type EngineRequest } from "./engine";
import type { PackedMlirInput } from "./buildPackedMlir";

class TestWorker {
  static instances: TestWorker[] = [];
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: { message: string }) => void) | null = null;
  onmessageerror: (() => void) | null = null;
  postMessage = vi.fn();
  terminate = vi.fn();

  constructor() {
    TestWorker.instances.push(this);
  }

  respond(data: unknown) {
    this.onmessage?.({ data });
  }
}

const compile: EngineRequest = { action: "compile", source: "module {}", entry: "main", options: {}, points: [{}] };
const run: EngineRequest = { ...compile, action: "run", points: [{ amplitude: 0.1 }, { amplitude: 0.2 }] };
const compiled = { ok: true, artifacts: { scheduled_mlir: "module {}" } };
const results = [{ metrics: { population: 0.25 } }, { metrics: { population: 0.5 } }];
const packed: PackedMlirInput = {
  words: [1n], clock: 2, quditCount: 1, slotCount: 0,
  carriers: [{ frequency: 5e9, readout: 6e9 }], parameters: [],
};

beforeEach(() => {
  TestWorker.instances = [];
  vi.useFakeTimers();
  vi.stubGlobal("Worker", TestWorker);
});

afterEach(() => {
  vi.runOnlyPendingTimers();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it("reuses the worker after compilation and forwards only the new job's progress", async () => {
  const compilation = new AbortController();
  const first = runEngine(compile, compilation.signal);
  const [worker] = TestWorker.instances;
  worker.respond(compiled);
  await expect(first).resolves.toEqual([compiled]);

  const progress = vi.fn();
  const second = runEngine(run, new AbortController().signal, progress);
  compilation.abort();
  expect(TestWorker.instances).toHaveLength(1);
  expect(worker.terminate).not.toHaveBeenCalled();
  expect(worker.postMessage).toHaveBeenNthCalledWith(2, expect.objectContaining({ request: run }));
  worker.respond({ progress: 2 });
  worker.respond({ ok: true, results });
  await expect(second).resolves.toEqual(results);
  expect(progress).toHaveBeenCalledOnce();
  expect(progress).toHaveBeenCalledWith(2);
});

it("cancels an active lease without affecting another job", async () => {
  const cancelled = new AbortController();
  const first = runEngine(compile, cancelled.signal);
  const second = runEngine(run, new AbortController().signal);
  const [abortedWorker, runningWorker] = TestWorker.instances;

  cancelled.abort(new Error("Cancelled by user"));
  await expect(first).rejects.toThrow("Cancelled by user");
  expect(abortedWorker.terminate).toHaveBeenCalledOnce();
  expect(runningWorker.terminate).not.toHaveBeenCalled();
  runningWorker.respond({ ok: true, results });
  await expect(second).resolves.toEqual(results);

  const third = runEngine(compile, new AbortController().signal);
  expect(runningWorker.postMessage).toHaveBeenCalledTimes(2);
  runningWorker.respond(compiled);
  await expect(third).resolves.toEqual([compiled]);
});

it("retains at most one idle worker and releases it after 30 seconds", async () => {
  const one = runEngine(compile, new AbortController().signal);
  const two = runEngine(compile, new AbortController().signal);
  const [first, second] = TestWorker.instances;
  first.respond(compiled);
  second.respond(compiled);
  await Promise.all([one, two]);
  expect(first.terminate).not.toHaveBeenCalled();
  expect(second.terminate).toHaveBeenCalledOnce();

  vi.advanceTimersByTime(30_000);
  expect(first.terminate).toHaveBeenCalledOnce();
  const three = runEngine(compile, new AbortController().signal);
  const replacement = TestWorker.instances[2];
  replacement.respond(compiled);
  await expect(three).resolves.toEqual([compiled]);
});

it("discards a failed engine so the next request can start fresh", async () => {
  const first = runEngine(compile, new AbortController().signal);
  const [worker] = TestWorker.instances;
  worker.respond({ ok: false, error: { message: "Engine could not start" } });
  await expect(first).rejects.toThrow("Engine could not start");
  expect(worker.terminate).toHaveBeenCalledOnce();

  const retry = runEngine(compile, new AbortController().signal);
  const replacement = TestWorker.instances[1];
  replacement.respond(compiled);
  await expect(retry).resolves.toEqual([compiled]);
});

it("rejects an unreadable response and stops its worker", async () => {
  const job = runEngine(compile, new AbortController().signal);
  const [worker] = TestWorker.instances;
  worker.onmessageerror?.();
  await expect(job).rejects.toThrow("unreadable result");
  expect(worker.terminate).toHaveBeenCalledOnce();
});

it("uses the same worker to warm, decode a Python recording, and schedule the resulting MLIR", async () => {
  const signal = new AbortController().signal;
  const warming = warmEngine(signal);
  const [worker] = TestWorker.instances;
  expect(worker.postMessage).toHaveBeenCalledWith(expect.objectContaining({ warm: true }));
  worker.respond({ ok: true });
  await warming;
  await warmEngine(signal);
  expect(worker.postMessage).toHaveBeenCalledTimes(1);

  const decoding = decodePackedMlir(packed, signal);
  expect(worker.postMessage).toHaveBeenNthCalledWith(2, expect.objectContaining({ packed }));
  worker.respond({ ok: true, mlir: "module {}" });
  expect(await decoding).toBe(compile.source);

  const scheduling = runEngine(compile, signal);
  expect(worker.postMessage).toHaveBeenNthCalledWith(3, expect.objectContaining({ request: compile }));
  worker.respond(compiled);
  await expect(scheduling).resolves.toEqual([compiled]);
  expect(TestWorker.instances).toHaveLength(1);
});

it("drops an invalid packed reply without affecting concurrent scheduling", async () => {
  const signal = new AbortController().signal;
  const decoding = decodePackedMlir(packed, signal);
  const scheduling = runEngine(compile, signal);
  const [decoder, scheduler] = TestWorker.instances;
  decoder.respond(compiled);
  await expect(decoding).rejects.toThrow("no packed MLIR");
  expect(decoder.terminate).toHaveBeenCalledOnce();
  expect(scheduler.terminate).not.toHaveBeenCalled();
  scheduler.respond(compiled);
  await expect(scheduling).resolves.toEqual([compiled]);
});
