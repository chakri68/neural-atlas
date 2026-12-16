import type { HoverCell } from "../atlas/AtlasCanvas";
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
}

export function HoverCard({
  provider,
  summary,
  kind,
  position,
  hover,
}: HoverCardProps) {
  const unit = "unit" in hover ? hover.unit : null;
  const act = useActivation(
    provider,
    unit !== null && !hover.notRecorded
      ? { kind, layer: hover.layer, unit, position }
      : null,
  );
  let title: string;
  let body: string;
  if (unit !== null) {
    title = `${blockName(hover.layer)} · MLP neuron ${unit}`;
    body = hover.notRecorded
      ? "Not recorded"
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
  return (
    <div className="hover-card" role="tooltip">
      <span className="accent">{title}</span>
      <span className={muted ? "muted" : undefined}>{body}</span>
    </div>
  );
}
