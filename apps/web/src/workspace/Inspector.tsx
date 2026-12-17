import type { Cell } from "../atlas/AtlasCanvas";
import { legendText, type Transform } from "../atlas/colour";
import { inspectorPartLine } from "../brain/parts";
import type { NatlasMap } from "../brain/mapFile";
import type { TraceProvider, TraceSummary } from "../trace/provider";
import { blockName, formatStored, layerPct } from "./format";
import { HelpLink } from "./HelpLink";
import { tokenText } from "./tokenText";
import { useActivation, useUnitHistory } from "./useActivation";

export interface InspectorProps {
  provider: TraceProvider;
  summary: TraceSummary;
  kind: string;
  selection: Cell | null;
  position: number;
  metric: "abs" | "signed";
  transform: Transform;
  shared: boolean;
  onGoTo(position: number): void;
  /** The map that applies, if any: adds the neuron's part. */
  map?: NatlasMap | null;
}

function History({
  values,
  position,
  n,
  onPick,
}: {
  values: (number | null)[];
  position: number;
  n: number;
  onPick(p: number): void;
}) {
  const BAR = 6;
  const H = 56;
  const finite = values.filter(
    (v): v is number => v !== null && Number.isFinite(v),
  );
  const max = Math.max(0, ...finite.map(Math.abs));
  return (
    <svg
      className="history"
      role="img"
      aria-label="History of |value| across all tokens"
      viewBox={`0 0 ${n * BAR} ${H}`}
      preserveAspectRatio="none"
    >
      <defs>
        <pattern
          id="na-hist-hatch"
          width="4"
          height="4"
          patternUnits="userSpaceOnUse"
          patternTransform="rotate(45)"
        >
          <rect width="4" height="4" fill="#0b0b0a" />
          <rect width="2" height="4" fill="#2b2925" />
        </pattern>
      </defs>
      {Array.from({ length: n }, (_, p) => {
        const v = values[p] ?? null;
        const x = p * BAR;
        const cur = p === position;
        const common = {
          "data-testid": "hist-bar",
          x,
          width: BAR - 1,
          onClick: () => onPick(p),
        };
        if (v === null)
          return (
            <rect
              key={p}
              {...common}
              data-state="not-recorded"
              y={0}
              height={H}
              fill="url(#na-hist-hatch)"
            />
          );
        if (!Number.isFinite(v))
          return (
            <rect
              key={p}
              {...common}
              data-state="non-finite"
              y={0}
              height={H}
              fill="var(--warn)"
            />
          );
        const h = max > 0 ? Math.max(1, (Math.abs(v) / max) * H) : 1;
        return (
          <rect
            key={p}
            {...common}
            data-state={cur ? "current" : "value"}
            y={H - h}
            height={h}
            fill={cur ? "var(--accent)" : "var(--muted)"}
          />
        );
      })}
    </svg>
  );
}

export function Inspector(p: InspectorProps) {
  const { summary, selection, position } = p;
  const unit = selection && "unit" in selection ? selection : null;
  const tok = summary.tokens[position];
  const recorded = tok?.recorded ?? false;
  const comp = unit
    ? summary.model.components.find(
        (c) => c.kind === p.kind && c.layer === unit.layer,
      )
    : undefined;
  const act = useActivation(
    p.provider,
    unit && recorded ? { kind: p.kind, ...unit, position } : null,
  );
  const hist = useUnitHistory(
    p.provider,
    unit ? { kind: p.kind, ...unit } : null,
  );
  const layer = unit?.layer ?? 0;
  const pct = layerPct(summary, p.kind, layer, p.shared);
  const next = summary.tokens[position + 1];

  let peak: number | null = null;
  if (hist) {
    let best = -1;
    hist.values.forEach((v, i) => {
      if (v !== null && Number.isFinite(v) && Math.abs(v) > best) {
        best = Math.abs(v);
        peak = i;
      }
    });
  }

  const partLine =
    p.map && unit ? inspectorPartLine(p.map, unit.layer, unit.unit) : null;

  const notRecorded = !recorded || (act !== null && "notRecorded" in act);
  const live = act && !("notRecorded" in act) ? act : null;

  return (
    <div className="inspector">
      <section>
        <h2>
          Selected neuron{" "}
          <HelpLink
            page="reading-the-atlas"
            anchor="the-inspector"
            label="Help: the inspector"
          />
        </h2>
        {unit ? (
          <>
            <div className="big">{`${blockName(unit.layer)} · MLP neuron ${unit.unit}`}</div>
            <code className="muted">
              {`${p.kind}[${unit.unit}] · input to ${comp?.module_path ?? "unknown module"}`}
            </code>
            {partLine ? <div data-testid="part-line">{partLine}</div> : null}
          </>
        ) : (
          <div className="muted">
            Select a neuron in the atlas to inspect it.
          </div>
        )}
      </section>
      {unit ? (
        <>
          <section className="ruled">
            <div className="muted small">
              {`At token ${position} `}
              <span className="text">{tok ? tokenText(tok.piece) : ""}</span>
              {next ? (
                <>
                  {" → predicts "}
                  <span className="text">{tokenText(next.piece)}</span>
                </>
              ) : null}
            </div>
            {notRecorded ? (
              <div className="value-row">
                <span className="muted">Not recorded</span>
              </div>
            ) : (
              <>
                <div className="value-row">
                  <span
                    data-testid="value"
                    className={live && live.rank === 0 ? "value warn" : "value"}
                  >
                    {live
                      ? formatStored(
                          live.rank === 0 ? NaN : live.value,
                          summary.manifest.capture.storage_dtype,
                        )
                      : "…"}
                  </span>
                  <span className="muted small">
                    {`recorded value · ${summary.manifest.capture.storage_dtype}`}
                  </span>
                </div>
                <div className="kv">
                  <span className="muted">Rank in layer</span>
                  {live ? (
                    <span
                      data-testid="rank"
                      className={live.rank === 0 ? "warn" : undefined}
                    >
                      {live.rank === 0
                        ? "non-finite"
                        : `${live.rank} of ${live.of}`}
                    </span>
                  ) : (
                    <span>…</span>
                  )}
                </div>
              </>
            )}
          </section>
          <section className="ruled">
            <div className="kv small muted">
              <span>History · all tokens</span>
              <span>|value|</span>
            </div>
            {hist ? (
              <History
                values={hist.values}
                position={position}
                n={summary.tokens.length}
                onPick={p.onGoTo}
              />
            ) : null}
            <button
              type="button"
              className="btn"
              disabled={peak === null}
              onClick={() => peak !== null && p.onGoTo(peak)}
            >
              {peak !== null
                ? `Go to peak (${tokenText(summary.tokens[peak]?.piece ?? "")})`
                : "Go to peak"}
            </button>
          </section>
        </>
      ) : null}
      <section className="ruled small">
        <h2>
          Measurement{" "}
          <HelpLink
            page="reading-the-atlas"
            anchor="colour-scales"
            label="Help: measurement and colour scale"
          />
        </h2>
        <div className="kv">
          <span className="muted">Metric</span>
          <span>
            {p.metric === "abs" ? "|value| at token" : "signed value at token"}
          </span>
        </div>
        <div className="kv">
          <span className="muted">Scale</span>
          <span>
            {legendText(p.transform, pct, p.shared).replace(/^Scale: /, "")}
          </span>
        </div>
        <div className="kv">
          <span className="muted">Coverage</span>
          <span>{`${summary.coverage.recordedPositions} of ${summary.tokens.length} tokens`}</span>
        </div>
        <div className="kv">
          <span className="muted">Storage</span>
          <span>
            {`Stored as ${summary.manifest.capture.storage_dtype} (computed ${summary.manifest.runtime.compute_dtype})`}
          </span>
        </div>
      </section>
      <p className="note">
        Bright means a large value, not an important one.{" "}
        <HelpLink
          page="reading-the-atlas"
          anchor="bright-does-not-mean-important"
        >
          Why?
        </HelpLink>
      </p>
    </div>
  );
}
