// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useId, useRef, useState } from "react";
import { renderToString } from "katex";
import ReactMarkdown from "react-markdown";
import { getGlossaryEntry } from "../../config/educationGlossary";
import { Icon } from "../../design/icons";
import { useExperimentStore } from "../../stores/experimentStore";
import "katex/dist/katex.min.css";
import "./LearnPanel.css";

function MarkdownCopy({ children }: { children: string }) {
  return <div className="pl-learn__copy"><ReactMarkdown>{children}</ReactMarkdown></div>;
}

export default function LearnPanel() {
  const topic = useExperimentStore(state => state.learnPanelTopic);
  const setTopic = useExperimentStore(state => state.setLearnPanelTopic);
  const [history, setHistory] = useState<string[]>([]);
  const panelRef = useRef<HTMLDialogElement>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const headingId = useId();
  const entry = topic ? getGlossaryEntry(topic) : undefined;
  const previousTopic = history[history.length - 1];
  const previous = previousTopic ? getGlossaryEntry(previousTopic) : undefined;
  const workflows = entry?.workflowTopics?.flatMap(key => {
    const concept = getGlossaryEntry(key);
    return concept ? [{ key, term: concept.term, description: concept.shortDefinition }] : [];
  });
  const related = entry?.relatedConcepts.flatMap(key => {
    const concept = getGlossaryEntry(key);
    return concept && !entry.workflowTopics?.includes(key) ? [{ key, term: concept.term }] : [];
  });

  function openTopic(key: string) {
    if (topic) setHistory(current => [...current, topic]);
    setTopic(key);
  }

  function goBack() {
    setHistory(current => current.slice(0, -1));
    setTopic(previousTopic);
  }

  useEffect(() => {
    const panel = panelRef.current;
    if (!panel) return;
    const opener = document.activeElement;
    panel.showModal();
    return () => {
      panel.close();
      if (opener instanceof HTMLElement && opener.isConnected) opener.focus({ preventScroll: true });
    };
  }, []);

  useEffect(() => {
    bodyRef.current?.scrollTo({ top: 0, behavior: "instant" });
    headingRef.current?.focus({ preventScroll: true });
  }, [topic]);

  return <dialog ref={panelRef} className="pl-drawer pl-learn" aria-labelledby={headingId}
    onCancel={event => { event.preventDefault(); setTopic(null); }}
    onClick={event => { if (event.target === event.currentTarget) setTopic(null); }}>
    <div className="pl-drawer__head">
      <h2 id={headingId} ref={headingRef} tabIndex={-1} className="min-w-0 break-words font-semibold">
        {entry?.term ?? "Learn"}
      </h2>
      <button type="button" className="pl-icon-button shrink-0" aria-label="Close learn panel"
        onClick={() => setTopic(null)}><Icon name="close" size={16} /></button>
    </div>

    <div className="pl-drawer__body pl-learn__body" ref={bodyRef}>
      {entry ? <>
        {previous && <button type="button" className="pl-button pl-learn__back" onClick={goBack}>Back to {previous.term}</button>}
        <p className="pl-learn__definition">{entry.shortDefinition}</p>
        {workflows && workflows.length > 0 && <section>
          <h3>Topics</h3>
          <ul className="pl-learn__topics">
            {workflows.map(({ key, term, description }) => {
              const titleId = `${headingId}-${key}`;
              const detailId = `${titleId}-description`;
              return <li key={key}>
                <button type="button" className="pl-button pl-learn__topic" onClick={() => openTopic(key)}
                  aria-labelledby={titleId} aria-describedby={detailId}>
                  <span id={titleId}>{term}</span>
                  <span id={detailId} className="pl-learn__topic-description">{description}</span>
                </button>
              </li>;
            })}
          </ul>
        </section>}
        <MarkdownCopy>{entry.deepDefinition}</MarkdownCopy>
        {entry.labContext && <section>
          <h3>In the lab</h3>
          <MarkdownCopy>{entry.labContext}</MarkdownCopy>
        </section>}
        {entry.keyEquations && entry.keyEquations.length > 0 && <section>
          <h3>Key equations</h3>
          <div className="pl-learn__equations">
            {entry.keyEquations.map((equation, index) => <div key={index}
              dangerouslySetInnerHTML={{ __html: renderToString(equation, {
                displayMode: true, throwOnError: false, trust: false,
              }) }} />)}
          </div>
        </section>}
        {entry.typicalValues && <section>
          <h3>Typical values</h3>
          <MarkdownCopy>{entry.typicalValues}</MarkdownCopy>
        </section>}
        {entry.commonPitfalls && <section>
          <h3>Common pitfalls</h3>
          <MarkdownCopy>{entry.commonPitfalls}</MarkdownCopy>
        </section>}
        {related && related.length > 0 && <section>
          <h3>Related concepts</h3>
          <ul className="flex flex-wrap gap-2">
            {related.map(({ key, term }) => <li key={key}>
              <button type="button" className="pl-button" onClick={() => openTopic(key)}>{term}</button>
            </li>)}
          </ul>
        </section>}
        {entry.references && entry.references.length > 0 && <section>
          <h3>References</h3>
          <ul className="pl-learn__references">
            {entry.references.map(({ label, url }) => <li key={label}>
              {url ? <a href={url} target="_blank" rel="noopener noreferrer">{label}</a> : label}
            </li>)}
          </ul>
        </section>}
      </> : <p>No help is available for this topic.</p>}
    </div>
  </dialog>;
}
