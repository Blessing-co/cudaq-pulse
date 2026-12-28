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
  recipes: RecipeItem[];
  onRecipe: (path: string) => void;
  path: string;
  target: string;
  entry: string;
  point: number;
  points: number;
  onPoint: (index: number) => void;
  immutable: boolean;
  dirty: boolean;
  requiresSave: boolean;
  onNewRecipe: () => void;
  onEditRecipe: () => void;
};

const CompilerToolbar = ({
  onCompile, onCancel, canCompile, isCompiling, canCancel, autoCompile, setAutoCompile,
  recipe, recipes, onRecipe, path, target, entry, point, points, onPoint, immutable, dirty, requiresSave,
  onNewRecipe, onEditRecipe,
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
      {!!recipes.length && !immutable && (
        <label className="flex min-w-0 max-w-full items-center gap-2">
          <span className="text-xs font-medium text-[var(--muted)]">Experiment</span>
          <select value={recipe} onChange={(event) => onRecipe(event.target.value)}
            className="min-w-0 max-w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-xs text-[var(--text)]">
            {!recipe && <option value="" disabled>Choose an experiment</option>}
            {recipes.map((item) => <option key={item.path} value={item.path}>{item.name ?? item.path}</option>)}
          </select>
        </label>
      )}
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
      {target && <span className="min-w-0 break-words text-xs text-[var(--muted)]">
        <Link className="hover:text-[var(--text)] hover:underline" to={{ pathname: "/run", search: new URLSearchParams({ recipe }).toString(), hash: "device" }}>{target}</Link>
        {entry && ` · ${entry}`}
      </span>}
      {path && !immutable && (
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className="rounded-md border border-[var(--border)] px-2 py-1 text-xs text-[var(--accent)]"
            onClick={onNewRecipe} data-command="new-experiment">New experiment</button>
          {recipe && <button type="button" className="rounded-md border border-[var(--border)] px-2 py-1 text-xs text-[var(--muted)]"
            onClick={onEditRecipe} data-command="edit-experiment">Edit experiment</button>}
          {recipe && canCompile && !dirty && (
            <Link className="rounded-md border border-[var(--border)] px-2 py-1 text-xs text-[var(--accent)] hover:border-[var(--accent)]"
              to={{ pathname: "/run", search: new URLSearchParams({ recipe }).toString() }}>Open in Run</Link>
          )}
        </div>
      )}
      {recipe && dirty && <span role="status" className="text-xs text-[var(--muted)]">
        {requiresSave ? "Save the working source to compile and run it." : "Save this draft to run your changes."}
      </span>}
      <span className="ml-auto hidden items-center gap-1 text-xs text-[var(--muted)] lg:inline-flex"><kbd>⌘</kbd><kbd>↵</kbd> compile</span>
    </div>
  );
};
export default CompilerToolbar;
