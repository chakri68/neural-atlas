import { legendText, type Transform } from "../atlas/colour";
import type { TraceSummary } from "../trace/provider";
import { layerPct } from "./format";
import { HelpLink } from "./HelpLink";

export interface LegendChipProps {
  summary: TraceSummary;
  kind: string;
  layer: number;
  transform: Transform;
  shared: boolean;
  view: "units" | "overview";
}

export function LegendChip(p: LegendChipProps) {
  const text =
    p.view === "overview"
      ? "Cell: RMS over a token's neurons · symlog per row"
      : legendText(
          p.transform,
          layerPct(p.summary, p.kind, p.layer, p.shared),
          p.shared,
        );
  return (
    <div className="legend" aria-label="Legend">
      <span>0</span>
      <span className="ramp" aria-hidden="true" />
      <span className="chip" data-testid="legend-text">
        {text}
      </span>
      <HelpLink
        page="reading-the-atlas"
        anchor="colour-scales"
        label="Help: colour scale"
      />
      <span className="nr">
        <span className="hatch swatch" aria-hidden="true" />
        <span>Not recorded</span>
      </span>
    </div>
  );
}
