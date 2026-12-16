import type { Cell } from "../atlas/AtlasCanvas";
import type { TraceSummary } from "../trace/provider";
import { blockName, kindLabel } from "./format";

export interface ModelNavigatorProps {
  summary: TraceSummary;
  kind: string;
  view: "units" | "overview";
  position: number;
  activeLayer: number | null;
  onFocus(target: Cell): void;
}

export function ModelNavigator(p: ModelNavigatorProps) {
  const { manifest, model } = p.summary;
  const layers = Array.from({ length: manifest.model.num_layers }, (_, i) => i);
  return (
    <nav className="navigator" aria-label="Layers">
      <h2>Model</h2>
      <div className="nav-row muted">
        <span>Embedding</span>
        <span className="small">Not recorded</span>
      </div>
      {layers.map((layer) => {
        const comp = model.components.find(
          (c) => c.kind === p.kind && c.layer === layer,
        );
        const open = p.activeLayer === layer;
        return (
          <button
            key={layer}
            type="button"
            className={`nav-row layer${open ? " on" : ""}${comp ? "" : " muted"}`}
            aria-current={open ? "true" : undefined}
            aria-label={blockName(layer)}
            disabled={!comp}
            onClick={() =>
              p.onFocus(
                p.view === "units"
                  ? { layer, unit: 0 }
                  : { layer, position: p.position },
              )
            }
          >
            <span>{blockName(layer)}</span>
            {open && comp ? (
              <span className="sub accent">{`${kindLabel(p.kind)} · ${comp.width.toLocaleString("en-US")}`}</span>
            ) : null}
            {!comp ? <span className="sub small">Not recorded</span> : null}
          </button>
        );
      })}
    </nav>
  );
}
