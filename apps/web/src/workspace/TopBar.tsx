import type { TraceSummary } from "../trace/provider";
import { kindLabel } from "./format";

export interface TopBarProps {
  summary: TraceSummary;
  name: string;
  note?: string | undefined;
  kind: string;
  leftOpen: boolean;
  rightOpen: boolean;
  onToggleLeft(): void;
  onToggleRight(): void;
  onOpen?: () => void;
  onExport(): void;
}

export function TopBar(p: TopBarProps) {
  const m = p.summary.manifest;
  return (
    <header className="topbar">
      <button
        type="button"
        className="icon-btn"
        aria-label={
          p.leftOpen ? "Hide model navigator" : "Show model navigator"
        }
        aria-pressed={p.leftOpen}
        onClick={p.onToggleLeft}
      >
        ☰
      </button>
      <a className="brand" href="#/">
        NEURAL ATLAS
      </a>
      <span className="muted">/</span>
      <span>{p.name}</span>
      {m.provenance === "synthetic" ? (
        <span className="badge">SYNTHETIC</span>
      ) : null}
      {p.note ? <span className="muted small">{p.note}</span> : null}
      <span className="muted small">
        {`${m.model.family} · ${kindLabel(p.kind)} · ${m.capture.storage_dtype}`}
      </span>
      <div className="spacer" />
      <button type="button" className="btn" onClick={p.onOpen}>
        Open
      </button>
      <button
        type="button"
        className="btn"
        disabled
        title="Comparison arrives after v1"
      >
        Compare
      </button>
      <button type="button" className="btn" onClick={p.onExport}>
        Export
      </button>
      <a className="btn" href="#/docs">
        Docs
      </a>
      <button
        type="button"
        className="icon-btn"
        aria-label={p.rightOpen ? "Hide inspector" : "Show inspector"}
        aria-pressed={p.rightOpen}
        onClick={p.onToggleRight}
      >
        ◨
      </button>
    </header>
  );
}
