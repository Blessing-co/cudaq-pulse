// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useMemo, useState, type CSSProperties } from "react";
import type { ScheduleEvent } from "../pulseCompiler";
import "./gantt.css";

function eventLabel(event: ScheduleEvent) {
  return event.operation ?? event.name ?? event.kind ?? event.id ?? "instruction";
}

function tone(kind: string) {
  if (/acq|measure|capture|readout/i.test(kind)) return "acquire";
  if (/probe/i.test(kind)) return "probe";
  if (/wait|sync|barrier|delay/i.test(kind)) return "wait";
  if (/freq|phase|gain|offset|register|set_|shift_/i.test(kind)) return "control";
  return "drive";
}

export default function ScheduleGantt({ events, linked, onLink, onPick, compact }: {
  events: ScheduleEvent[]; linked: number | null; onLink: (index: number | null) => void; onPick: (index: number) => void; compact?: boolean;
}) {
  const [open, setOpen] = useState(true);
  const { lanes, count, end } = useMemo(() => {
    const grouped = new Map<string, Array<{ event: ScheduleEvent; index: number; start: number; end: number; row: number }>>();
    let count = 0;
    let end = 1;
    events.forEach((event, index) => {
      if (typeof event.start_ns !== "number") return;
      const channel = event.channel ?? "program";
      let lane = grouped.get(channel);
      if (!lane) { lane = []; grouped.set(channel, lane); }
      const finish = event.start_ns + (event.duration_ns ?? 0);
      lane.push({ event, index, start: event.start_ns, end: finish, row: 0 });
      end = Math.max(end, finish);
      count++;
    });
    const lanes = Array.from(grouped, ([name, instructions]) => {
      const rows: Array<{ start: number; end: number }> = [];
      for (const instruction of [...instructions].sort((left, right) => left.start - right.start)) {
        const { start, end } = instruction;
        // A channel can contain simultaneous operations from exclusive branches.
        const available = rows.findIndex(row => row.end <= start && row.start !== start);
        const row = available === -1 ? rows.length : available;
        rows[row] = { start, end };
        instruction.row = row;
      }
      return { name, instructions, rows: rows.length };
    });
    return { lanes, count, end };
  }, [events]);
  if (!count) return null;
  const linkedEvent = linked === null ? undefined : events[linked];
  const instructionPicker = compact && count <= 256;

  return <section className="pl-gantt" aria-label="Schedule Gantt">
    <header className="pl-gantt__bar">
      <button type="button" className="pl-gantt__toggle" aria-expanded={open} onClick={() => setOpen(!open)}>Schedule</button>
      <span className="pl-gantt__meta">{count} timed {count === 1 ? "instruction" : "instructions"} · {lanes.length} {lanes.length === 1 ? "channel" : "channels"} · {Number(end.toPrecision(6))} ns</span>
      <span className="pl-gantt__hint" role="status">{linkedEvent
        ? `${eventLabel(linkedEvent)} · ${linkedEvent.channel ?? "program"} · ${linkedEvent.start_ns} ns${linkedEvent.duration_ns ? ` + ${linkedEvent.duration_ns} ns` : ""}`
        : instructionPicker ? "" : "Inspect a scheduled instruction"}</span>
    </header>
    {open && <div className="pl-gantt__body" onPointerLeave={() => onLink(null)}>
      {lanes.map(({ name, instructions, rows }) => <div key={name} className="pl-gantt__lane">
        <span className="pl-gantt__lane-name" title={name}>{name}</span>
        <div className={`pl-gantt__track${rows > 1 ? " is-stacked" : ""}`} style={{ "--gantt-rows": rows } as CSSProperties}>
          {instructions.map(({ event, index, start, row }) => {
            const width = (event.duration_ns ?? 0) / end * 100;
            const label = eventLabel(event);
            return <button key={index} type="button" className={`pl-gantt__bar-item pl-tone-${tone(label)}${width === 0 ? " is-instant" : ""}${linked === index ? " is-linked" : ""}`}
              style={{ "--gantt-row": row, left: `${start / end * 100}%`,
                width: width === 0 ? undefined : `max(3px, ${width}%)` } as CSSProperties}
              aria-label={`Instruction ${index} ${label} on ${name} at ${event.start_ns} ns${event.duration_ns ? ` for ${event.duration_ns} ns` : ""}`}
              onPointerEnter={() => onLink(index)} onFocus={() => onLink(index)} onBlur={() => onLink(null)} onClick={() => onPick(index)}>
              <span className="pl-gantt__label">{label}</span>
            </button>;
          })}
        </div>
      </div>)}
    </div>}
    {open && instructionPicker && <div className="pl-gantt__picker">
      <select aria-label="Scheduled instruction" value={linked ?? ""} onChange={event => onPick(Number(event.currentTarget.value))}>
        <option value="" disabled>Inspect an instruction</option>
        {lanes.flatMap(({ name, instructions }) => instructions.map(({ event, index }) =>
          <option key={index} value={index}>{index + 1}. {eventLabel(event)} · {name} · {event.start_ns} ns</option>,
        ))}
      </select>
    </div>}
  </section>;
}
