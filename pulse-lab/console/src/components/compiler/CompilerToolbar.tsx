import { Link } from "react-router-dom";
import type { RecipeItem } from "./pulseCompiler";

type ToolbarProps = {
  onCompile: () => void;
  onCancel: () => void;
  canCompile: boolean;
  isCompiling: boolean;
  canCancel: boolean;
  autoCompile: boolean;
  setAutoCompile: (on: boolean) => void;
  recipe: string;
  point: number;
  points: number;
  onPoint: (index: number) => void;
  dirty: boolean;
  requiresSave: boolean;
};

const CompilerToolbar = ({
  onCompile, onCancel, canCompile, isCompiling, canCancel, autoCompile, setAutoCompile,
  recipe, point, points, onPoint, dirty, requiresSave,
}: ToolbarProps) => {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg border border-[var(--border)] bg-[var(--panel)] px-4 py-2">
      <button onClick={onCompile} disabled={!canCompile || isCompiling} data-command="compile" data-command-label="Compile the current experiment" data-command-shortcut="⌘ ↵"
        className="flex items-center gap-1.5 rounded-md bg-[var(--accent)] px-3 py-1.5 text-xs font-bold text-black transition-colors hover:brightness-110 disabled:opacity-50">
        {isCompiling
          ? <svg className="h-3.5 w-3.5 animate-spin" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
            </svg>
          : <svg className="h-3.5 w-3.5" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
              <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM9.555 7.168A1 1 0 008 8v4a1 1 0 001.555.832l3-2a1 1 0 000-1.664l-3-2z" clipRule="evenodd" />
            </svg>}
        {isCompiling ? "Compiling" : "Compile"}
      </button>
      {isCompiling && <button type="button" disabled={!canCancel} onClick={onCancel} className="text-xs text-[var(--muted)] disabled:opacity-50">Cancel</button>}
      <label className="flex cursor-pointer items-center gap-1.5 text-xs text-[var(--muted)] hover:text-[var(--text)]">
        <input type="checkbox" aria-label="Auto compile" checked={autoCompile} disabled={!canCompile} onChange={(e) => setAutoCompile(e.target.checked)}
          className="h-3.5 w-3.5 rounded border-[var(--border)] accent-[var(--accent)]" />
        Auto
      </label>
      <div className="h-5 w-px bg-[var(--border)]" aria-hidden="true" />
      {recipe && (
        <label className="flex items-center gap-1.5 text-xs font-medium text-[var(--muted)]">
          Point
          <input type="number" min={1} max={points} value={point + 1}
            onChange={(event) => {
              const value = event.currentTarget.valueAsNumber;
              if (Number.isSafeInteger(value) && value >= 1 && value <= points) onPoint(value - 1);
            }}
            className="w-16 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-xs text-[var(--text)]" />
        </label>
      )}
      {recipe && dirty && <span role="status" className="text-xs text-[var(--muted)]">
        {requiresSave ? "Save the working source to compile and run it." : "Save this draft to run your changes."}
      </span>}
      <span className="ml-auto hidden items-center gap-1 text-xs text-[var(--muted)] lg:inline-flex"><kbd>⌘</kbd><kbd>↵</kbd> compile</span>
    </div>
  );
};
export default CompilerToolbar;

export function CompilerExperimentActions({ recipe, recipes, onRecipe, onNew, onEdit, ready }: {
  recipe?: string; recipes: RecipeItem[]; onRecipe: (path: string) => void;
  onNew: () => void; onEdit: () => void; ready: boolean;
}) {
  return <div className="space-y-2">
    {recipes.length > 1 && <label className="grid min-w-0 gap-1 text-[var(--pl-fg-muted)]">
      Experiment for this file
      <select value={recipe ?? ""} onChange={event => onRecipe(event.target.value)}
        className="min-w-0 rounded border border-[var(--pl-line-input)] bg-[var(--pl-surface-1)] px-2 py-1.5 text-[var(--pl-fg)]">
        <option value="" disabled>Choose an experiment</option>
        {recipes.map(item => <option key={item.path} value={item.path}>{item.name}</option>)}
      </select>
    </label>}
    <div className="flex flex-wrap gap-1">
      {recipe
        ? <button type="button" className="pl-button pl-button--sm" onClick={onEdit} data-command="edit-experiment">Edit experiment</button>
        : <button type="button" className="pl-button pl-button--sm" onClick={onNew} data-command="new-experiment">New experiment</button>}
      {recipe && ready && <Link className="pl-button pl-button--sm"
        to={{ pathname: "/run", search: new URLSearchParams({ recipe }).toString() }}>Open in Run</Link>}
      {recipe && <button type="button" className="pl-button pl-button--sm pl-button--quiet" onClick={onNew} data-command="new-experiment">New experiment</button>}
    </div>
  </div>;
}
