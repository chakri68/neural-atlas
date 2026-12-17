import type { HoverCell } from "../atlas/AtlasCanvas";
import { hoverPartLines } from "../brain/parts";
import type { NatlasMap } from "../brain/mapFile";
import type { TraceProvider, TraceSummary } from "../trace/provider";
import { blockName, formatValue } from "./format";
import { tokenText } from "./tokenText";
import { useActivation } from "./useActivation";

export interface HoverCardProps {
  provider: TraceProvider;
  summary: TraceSummary;
  kind: string;
  position: number;
  hover: HoverCell;
  /** The map that applies, if any: adds the neuron's part and block. */
  map?: NatlasMap | null;
}

export function HoverCard({
  provider,
  summary,
  kind,
  position,
  hover,
  map,
}: HoverCardProps) {
  const unit = "unit" in hover ? hover.unit : null;
  const act = useActivation(
    provider,
    unit !== null && !hover.notRecorded && hover.pooled === undefined
      ? { kind, layer: hover.layer, unit, position }
      : null,
  );
  let title: string;
  let body: string;
  if (unit !== null) {
    title = `${blockName(hover.layer)} · ${hover.pooled !== undefined ? "MLP neurons" : `MLP neuron ${unit}`}`;
    body = hover.notRecorded
      ? "Not recorded"
      : hover.pooled !== undefined
        ? `Pooled cell · largest |value| of ${hover.pooled} neurons`
        : act === null
          ? "…"
          : "notRecorded" in act
            ? "Not recorded"
            : act.rank === 0
              ? "non-finite"
              : formatValue(act.value);
  } else {
    const p = (hover as { position: number }).position;
    const tok = summary.tokens[p];
    title = `${blockName(hover.layer)} · token ${p}${tok ? ` ${tokenText(tok.piece)}` : ""}`;
    const rms = summary.stats.kinds[kind]?.layers.find(
      (l) => l.layer === hover.layer,
    )?.token_rms[p];
    body = hover.notRecorded
      ? "Not recorded"
      : rms === null || rms === undefined
        ? "non-finite"
        : `RMS ${formatValue(rms).slice(1)}`;
  }
  const muted = body === "Not recorded";
  const partLines =
    map && unit !== null && hover.pooled === undefined
      ? hoverPartLines(map, hover.layer, unit)
      : [];
  return (
    <div className="hover-card" role="tooltip">
      <span className="accent">{title}</span>
      <span className={muted ? "muted" : undefined}>{body}</span>
      {partLines.map((l) => (
        <span key={l}>{l}</span>
      ))}
    </div>
  );
}
