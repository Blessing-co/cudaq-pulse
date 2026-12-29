// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const functionName = /^\s*func\.func(?:\s+(?:private|public|nested))?\s+@("[^"]+"|[\w.$-]+)\s*\(/;
const operationName = /^\s*(?:(%[\w.$-]+(?::\s*\d+)?(?:\s*,\s*%[\w.$-]+(?::\s*\d+)?)*)\s*=\s*)?(?:"([\w.-]+)"|([\w-]+\.[\w.-]+))(?=\s|\(|$)/;
type Region = { operation: Operation; arm: "body" | "else" };
type Operation = { name: string; line: number; operands: string[]; shape: string; regions: Region[] };
type Definition = { operation: Operation; slot: number };
type FunctionBody = {
  operations: Operation[];
  definitions: Map<string, Definition[]>;
  floatArguments: Set<string>;
  loopArguments: Map<string, { operation: Operation; initial: string }[]>;
};

const valueName = /%[\w.$-]+(?:#\d+)?/g;
const timing = /\s*<\{(?:\s*(?:(?:start_cycles|duration_cycles)\s*=\s*-?\d+\s*:\s*i64|period_cycles\s*=\s*array<i64(?::[\d,\s-]+)?>)\s*,?)+\}>/;
const fileLocation = /\s+loc\((?:"(?:[^"\\]|\\.)+":\d+:\d+|#[\w.$-]+)\)\s*$/;

function indexOperations(lines: string[]) {
  const functions = new Map<string, FunctionBody | null>();
  let scope: FunctionBody | null = null;
  const regions: { region: Region; indent: number }[] = [];
  lines.forEach((text, index) => {
    const name = functionName.exec(text)?.[1];
    if (name) {
      const floatArguments = new Set(Array.from(text.matchAll(/(%[\w.$-]+)\s*:\s*f64\b/g), argument => argument[1]));
      scope = functions.has(name) ? null : { operations: [], definitions: new Map(), floatArguments, loopArguments: new Map() };
      functions.set(name, scope);
      regions.length = 0;
      return;
    }
    if (/^\s*module\b/.test(text)) scope = null;
    if (!scope) return;
    if (!text.trim() || /^\s*\/\//.test(text)) return;
    const indent = text.length - text.trimStart().length;
    const region = regions[regions.length - 1];
    if (region && region.indent === indent && /^\s*}\s*else\s*{\s*$/.test(text)) {
      region.region = { ...region.region, arm: "else" };
      return;
    }
    while (regions.length && indent <= regions[regions.length - 1].indent) regions.pop();
    const match = operationName.exec(text);
    if (!match) return;
    const opcode = match[2] ?? match[3];
    const body = text.slice(match[0].length).replace(fileLocation, "");
    const block = body.trimEnd().endsWith("{");
    const forHeader = opcode === "scf.for" ? /^\s*%[\w.$-]+\s*=\s*(%[\w.$-]+)\s+to\s+(%[\w.$-]+)\s+step\s+(%[\w.$-]+)/.exec(body) : null;
    const branch = opcode === "scf.if" ? /^\s*(%[\w.$-]+(?:#\d+)?)/.exec(body) : null;
    const classical = opcode === "classical.submit" || opcode === "classical.wait";
    const shape = body.replace(timing, "").replace(valueName, "%")
      .replace(/\s*\{classical\.[^{}]*\}/g, match => classical ? "" : match).replace(/\s+/g, " ").trim();
    const operation = {
      name: opcode,
      line: index + 1,
      operands: forHeader?.slice(1) ?? branch?.slice(1) ?? body.split(/[{:]/, 1)[0].match(valueName) ?? [],
      shape: forHeader ? "bounds" : branch ? "condition" : shape,
      regions: regions.map(({ region }) => region),
    };
    scope.operations.push(operation);
    if (block) regions.push({ region: { operation, arm: "body" }, indent });
    if (forHeader) {
      for (const [, argument, initial] of (body.match(/\biter_args\(([^()]*)\)/)?.[1] ?? "")
        .matchAll(/(%[\w.$-]+)\s*=\s*(%[\w.$-]+(?:#\d+)?)/g)) {
        const aliases = scope.loopArguments.get(argument) ?? [];
        aliases.push({ operation, initial });
        scope.loopArguments.set(argument, aliases);
      }
    }
    const define = (value: string, slot: number) => {
      if (!scope) return;
      const definitions = scope.definitions.get(value) ?? [];
      definitions.push({ operation, slot });
      scope.definitions.set(value, definitions);
    };
    let slot = 0;
    for (const [, name, count] of (match[1] ?? "").matchAll(/(%[\w.$-]+)(?::\s*(\d+))?/g)) {
      define(name, slot);
      if (count) {
        const size = Math.min(Number(count), 64);
        for (let result = 0; result < size; result++) define(name + "#" + result, slot + result);
        slot += size;
      } else slot++;
    }
  });
  return functions;
}

function resolveValue(body: FunctionBody, consumer: Operation, operand: string): { value: string; definition?: Definition } {
  let [scope, value] = [consumer, operand];
  // A block argument names its loop's initial value in the surrounding scope.
  // Printed SSA names may be reused independently in the then and else regions.
  while (scope.regions.length) {
    const aliases = body.loopArguments.get(value) ?? [];
    const alias = [...scope.regions].reverse().map(region => aliases.find(item => item.operation === region.operation)).find(Boolean);
    if (!alias) break;
    [scope, value] = [alias.operation, alias.initial];
  }
  const candidates = (body.definitions.get(value) ?? []).filter(({ operation }) => operation.line < scope.line &&
    operation.regions.every((region, index) => region.operation === scope.regions[index]?.operation && region.arm === scope.regions[index]?.arm));
  const depth = Math.max(-1, ...candidates.map(({ operation }) => operation.regions.length));
  const nearest = candidates.filter(({ operation }) => operation.regions.length === depth);
  return { value, definition: nearest.length === 1 ? nearest[0] : undefined };
}

function uniqueOperations(operations: Operation[], key: (operation: Operation) => string | undefined) {
  const indexed = new Map<string, Operation | null>();
  for (const operation of operations) {
    const id = key(operation);
    if (id !== undefined) indexed.set(id, indexed.has(id) ? null : operation);
  }
  return indexed;
}

function operandSignature(operation: Operation, body: FunctionBody) {
  const producers = operation.operands.map(value => resolveValue(body, operation, value).definition);
  if (!producers.some(item => item?.operation.name.startsWith("pulse.")) || !producers.every(Boolean)) return;
  return JSON.stringify([operation.name, producers.map(item => [item!.operation.name, item!.slot])]);
}

/** Match Pulse operations within corresponding functions, without assuming the compiler preserves their order. */
export function uniqueMlirOperationLines(source: string, output: string[], entry?: string) {
  const sourceIndex = indexOperations(source.split(/\r?\n/));
  const outputIndex = indexOperations(output);
  const renamedEntry = entry && sourceIndex.has(entry) && !outputIndex.has(entry) &&
    outputIndex.size === 1 && outputIndex.has("main") ? entry : undefined;
  const result = new Map<number, number>();
  for (const [name, after] of outputIndex) {
    const before = sourceIndex.get(renamedEntry ?? name);
    if (!before || !after) continue;
    const pairs = new Map<Operation, Operation>();
    const taken = new Set<Operation>();
    const inputOps = before.operations.filter(operation => operation.name.startsWith("pulse."));
    const outputOps = after.operations.filter(operation => operation.name.startsWith("pulse."));
    const match = (inputKey: (op: Operation) => string | undefined, outputKey: (op: Operation) => string | undefined) => {
      const inputs = uniqueOperations(inputOps, inputKey);
      for (const [key, output] of uniqueOperations(outputOps, outputKey)) {
        const input = inputs.get(key);
        if (input && output && !pairs.has(output) && !taken.has(input)) {
          pairs.set(output, input);
          taken.add(input);
        }
      }
    };
    match(operation => operation.name, operation => operation.name);
    match(operation => operandSignature(operation, before), operation => operandSignature(operation, after));

    // When both consumers are mapped, their operand slots can identify a renamed
    // waveform producer even when the compiler specialized its scalar inputs.
    const candidates = new Map<Operation, Set<Operation>>();
    for (const [output, input] of pairs) {
      if (output.operands.length !== input.operands.length) continue;
      output.operands.forEach((value, slot) => {
        const left = resolveValue(before, input, input.operands[slot]).definition;
        const right = resolveValue(after, output, value).definition;
        if (!left || !right || left.slot !== right.slot || left.operation.name !== right.operation.name ||
            !right.operation.name.startsWith("pulse.") || pairs.has(right.operation) || taken.has(left.operation)) return;
        const choices = candidates.get(right.operation) ?? new Set<Operation>();
        choices.add(left.operation);
        candidates.set(right.operation, choices);
      });
    }
    const counts = new Map<Operation, number>();
    for (const choices of candidates.values()) for (const input of choices) counts.set(input, (counts.get(input) ?? 0) + 1);
    for (const [output, choices] of candidates) {
      const [input] = choices;
      if (choices.size === 1 && counts.get(input) === 1) pairs.set(output, input);
    }
    for (const [output, input] of pairs) result.set(output.line, input.line);
  }
  return result;
}

/** Match operations through their data dependencies and enclosing control-flow regions. */
export function uniqueScheduledPythonLines(captured: string, scheduled: string[], entry?: string,
  bindings: Record<string, unknown> = {}) {
  const beforeFunctions = indexOperations(captured.split(/\r?\n/));
  const afterFunctions = indexOperations(scheduled);
  const result = new Map<number, number>();
  const supported = /^(?:pulse\.(?:get_\w+_line|drive|probe|readout|acquire|sync(?:_move)?|wait|move|is_set|(?:set|shift)_(?:phase|frequency)|square|gaussian|drag|cosine|gaussian_square|tanh_ramp|custom_samples|derivative|scale|add|sub|mul|neg)|scf\.(?:if|for)|classical\.(?:submit|wait)|arith\.(?:add[fi]|sub[fi]|mul[fi]|divf|divsi|floordivsi|remsi|negf))$/;
  const renamedEntry = entry && beforeFunctions.has(entry) && !afterFunctions.has(entry) &&
    afterFunctions.size === 1 && afterFunctions.has("main") ? entry : undefined;
  let parameterNames: string[] = [];
  const parameters = /\bpulse\.param_names\s*=\s*(\[[^\n\]]*\])/.exec(captured)?.[1];
  if (parameters) {
    try { parameterNames = JSON.parse(parameters); } catch { /* A malformed header provides no binding evidence. */ }
  }

  for (const [name, after] of afterFunctions) {
    const before = beforeFunctions.get(renamedEntry ?? name);
    if (!before || !after || [before, after].some(body => body.operations.length > 768 ||
        body.operations.some(op => op.name.startsWith("cf.")))) continue;
    const { floatArguments } = before;
    const constants = new Map<string, number | undefined>();
    const argumentsByName = new Map(parameterNames.length === floatArguments.size
      ? [...floatArguments].map((argument, index) => [argument, bindings[parameterNames[index]]] as const) : []);
    const constant = (definition?: Definition | null) => {
      if (definition?.operation.name !== "arith.constant") return;
      const decimal = /^([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*:\s*f64$/i.exec(definition.operation.shape)?.[1];
      if (decimal !== undefined && Number.isFinite(Number(decimal))) return Number(decimal);
    };
    const scalar = (consumer: Operation, operand: string): number | undefined => {
      const { value, definition } = resolveValue(before, consumer, operand);
      const key = definition ? `${definition.operation.line}:${definition.slot}` : value;
      if (constants.has(key)) return constants.get(key);
      constants.set(key, undefined);
      const bound = !definition && argumentsByName.get(value);
      if (typeof bound === "number" && Number.isFinite(bound)) {
        constants.set(key, bound);
        return bound;
      }
      let computed = constant(definition);
      if (definition && computed === undefined && /:\s*f64$/.test(definition.operation.shape)) {
        const [a, b] = definition.operation.operands.map(operand => scalar(definition.operation, operand));
        if (a !== undefined) {
          switch (definition.operation.name) {
            case "arith.negf": computed = -a; break;
            case "arith.addf": if (b !== undefined) computed = a + b; break;
            case "arith.subf": if (b !== undefined) computed = a - b; break;
            case "arith.mulf": if (b !== undefined) computed = a * b; break;
            case "arith.divf": if (b !== undefined) computed = a / b; break;
          }
        }
      }
      if (computed !== undefined && !Number.isFinite(computed)) return;
      constants.set(key, computed);
      return computed;
    };
    const cache = new Map<string, boolean>();
    const matches = (input: Operation, output: Operation): boolean => {
      if (input.name !== output.name || input.shape !== output.shape || input.operands.length !== output.operands.length) return false;
      // Canonicalization hoists identical constants out of branch and loop bodies.
      if (input.name === "arith.constant") return true;
      if (input.regions.length !== output.regions.length) return false;
      const key = `${input.line}:${output.line}`;
      const known = cache.get(key);
      if (known !== undefined) return known;
      cache.set(key, false);
      const sameInputs = input.regions.every((region, index) => {
        const other = output.regions[index];
        return region.arm === other.arm && /^scf\.(?:if|for)$/.test(region.operation.name) && matches(region.operation, other.operation);
      }) && input.operands.every((operand, index) => {
        const { value, definition: left } = resolveValue(before, input, operand);
        const { definition: right } = resolveValue(after, output, output.operands[index]);
        const known = scalar(input, operand);
        const evaluated = constant(right);
        if (known !== undefined && evaluated !== undefined) return Object.is(known, evaluated);
        if (!left && floatArguments.has(value)) {
          return known === undefined && evaluated !== undefined;
        }
        return Boolean(left && right && left.slot === right.slot && matches(left.operation, right.operation));
      });
      cache.set(key, sameInputs);
      return sameInputs;
    };
    const candidates = new Map<Operation, Operation[]>();
    const counts = new Map<Operation, number>();
    const inputs = before.operations.filter(op => supported.test(op.name));
    for (const output of after.operations.filter(op => supported.test(op.name))) {
      const matchesForOutput = inputs.filter(input => matches(input, output));
      candidates.set(output, matchesForOutput);
      for (const input of matchesForOutput) counts.set(input, (counts.get(input) ?? 0) + 1);
    }
    for (const [output, [input, ...others]] of candidates) {
      if (input && !others.length && counts.get(input) === 1) result.set(output.line, input.line);
    }
  }
  return result;
}
