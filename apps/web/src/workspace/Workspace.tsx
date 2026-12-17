import { useEffect, useMemo, useState } from "react";
import { useStore } from "zustand";
import { downloadBlob, isAbort, type MapSource } from "../app/session";
import { AtlasCanvas } from "../atlas/AtlasCanvas";
import { BrainCanvas } from "../brain/BrainCanvas";
import { fetchExampleMap, fetchLabMap } from "../brain/mapLoad";
import type { NatlasMap } from "../brain/mapFile";
import { partLabel } from "../brain/parts";
import { LoadMap } from "./LoadMap";
import type { Transform } from "../atlas/colour";
import type { TraceProvider, TraceSummary } from "../trace/provider";
import { PRIVACY_NOTE } from "../app/privacy";
import { blockName, kindLabel } from "./format";
import { HoverCard } from "./HoverCard";
import { Inspector } from "./Inspector";
import { useKeyboard } from "./keyboard";
import { ViewCaption } from "./ViewCaption";
import { ViewSwitcher } from "./ViewSwitcher";
import { LegendChip } from "./LegendChip";
import { ModelNavigator } from "./ModelNavigator";
import { StatusBar, type Verification } from "./StatusBar";
import { createWorkspaceStore } from "./store";
import { TokenTimeline } from "./TokenTimeline";
import { TopBar } from "./TopBar";
import "./workspace.css";

export interface WorkspaceProps {
  provider: TraceProvider;
  summary: TraceSummary;
  /** The opened bytes, kept for Export. */
  source: { blob: Blob; name: string };
  /** Licence note of a gallery recording, shown in the top bar. */
  note?: string;
  /** Captured by the local lab: remind about privacy before the first Export. */
  fromLab?: boolean;
  /** Where this example's map is served; the viewer fetches and matches it. */
  mapSource?: MapSource;
  onOpen?: () => void;
  /** Called on verification or rendering failures (Task 7 shows the error screen). */
  onError?: (err: unknown) => void;
}

/** Fit keeps the legend row (bottom) and the minimap (right) clear. */
const FIT_INSET_BOTTOM = 48;
const FIT_INSET_RIGHT = 136;

/** The privacy reminder shows once per page load, before the first Export of a lab recording. */
let privacyAcknowledged = false;

const NOT_RECORDED_NOTE =
  "The final token was emitted but never fed back through the model, so no activations exist for it.";

const errorText = (e: unknown): string =>
  (e as { userMessage?: string } | null)?.userMessage ??
  (e instanceof Error ? e.message : String(e));

export function Workspace({
  provider,
  summary,
  source,
  note,
  fromLab,
  mapSource,
  onOpen,
  onError,
}: WorkspaceProps) {
  const store = useMemo(() => createWorkspaceStore(summary), [summary]);
  const s = useStore(store);
  useKeyboard(store);

  const kind = summary.coverage.kinds.includes("mlp.intermediate")
    ? "mlp.intermediate"
    : (summary.coverage.kinds[0] ?? "mlp.intermediate");

  const [verification, setVerification] = useState<Verification>({
    state: "running",
    done: 0,
    total: 0,
  });
  const [fatal, setFatal] = useState<unknown>(null);
  const fail = (e: unknown) => {
    if (isAbort(e)) return;
    setFatal(e);
    onError?.(e);
  };

  useEffect(() => {
    let live = true;
    provider
      .verifyAll(
        (done, total) =>
          live && setVerification({ state: "running", done, total }),
      )
      .then(
        () => live && setVerification({ state: "verified" }),
        (e: unknown) => {
          if (!live || isAbort(e)) return;
          setVerification({ state: "failed" });
          setFatal(e);
          onError?.(e);
        },
      );
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [provider]);

  // An example lists its map; a lab recording asks the lab. A miss is silent (blocks are shown).
  useEffect(() => {
    if (!mapSource && !fromLab) return;
    const ctl = new AbortController();
    const apply = (r: NatlasMap | Error | null) => {
      if (ctl.signal.aborted || r === null) return;
      if (r instanceof Error)
        store.getState().setMapStatus(`Could not read this map: ${r.message}`);
      else store.getState().setMap(r);
    };
    const run = mapSource
      ? fetchExampleMap(mapSource, ctl.signal)
      : fetchLabMap(summary, ctl.signal);
    run.then(apply, () => undefined);
    return () => ctl.abort();
  }, [store, summary, mapSource, fromLab]);

  useEffect(() => {
    if (!s.playing) return;
    const id = window.setInterval(
      () => store.getState().tick(),
      1000 / s.speed,
    );
    return () => window.clearInterval(id);
  }, [s.playing, s.speed, store]);

  const tok = summary.tokens[s.position];
  const unrecorded = tok ? !tok.recorded : false;
  const shared = s.scaleMode === "shared";
  const legendLayer = s.selection?.layer ?? s.hover?.layer ?? 0;
  const activeLayer = s.selection?.layer ?? null;

  // Brain, with a map: "Show block" or a pinned part (one at most). A new map starts with neither.
  const [focus, setFocus] = useState<{
    map: NatlasMap;
    block: number | null;
    part: number | null;
  } | null>(null);
  const live = s.map && focus?.map === s.map ? focus : null;
  const shownBlock = live?.block ?? null;
  const pinnedPart = live?.part ?? null;
  const setShowBlock = (block: number | null) =>
    setFocus(s.map ? { map: s.map, block, part: null } : null);
  const setPinnedPart = (part: number | null) =>
    setFocus(s.map ? { map: s.map, block: null, part } : null);

  const [privacyOpen, setPrivacyOpen] = useState(false);
  const exportBytes = () => {
    if (fromLab && !privacyAcknowledged) {
      setPrivacyOpen(true);
      return;
    }
    downloadBlob(source.blob, source.name);
  };
  const acknowledge = (exportNow: boolean) => {
    privacyAcknowledged = true;
    setPrivacyOpen(false);
    if (exportNow) downloadBlob(source.blob, source.name);
  };

  if (fatal !== null) {
    return (
      <div className="workspace">
        <div className="fatal" role="alert">
          <h2>Cannot show this recording</h2>
          <p>{errorText(fatal)}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="workspace">
      <TopBar
        summary={summary}
        name={source.name}
        note={note}
        kind={kind}
        leftOpen={s.leftOpen}
        rightOpen={s.rightOpen}
        onToggleLeft={s.toggleLeft}
        onToggleRight={s.toggleRight}
        onOpen={onOpen}
        onExport={exportBytes}
      />
      {privacyOpen ? (
        <div className="privacy-note" role="note">
          <span>{PRIVACY_NOTE}</span>
          <button
            type="button"
            className="btn"
            onClick={() => acknowledge(true)}
          >
            Export anyway
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => acknowledge(false)}
          >
            Dismiss
          </button>
        </div>
      ) : null}
      <div className="body">
        {s.leftOpen ? (
          <aside className="sidebar left" aria-label="Model navigator">
            <ModelNavigator
              summary={summary}
              kind={kind}
              view={s.atlasView}
              position={s.position}
              activeLayer={activeLayer}
              onFocus={(t) => s.camCommand("focus", t)}
            />
          </aside>
        ) : null}
        <main className="stage">
          <div className="toolbar">
            <div className="toolbar-start">
              <span className="chip active">{kindLabel(kind)}</span>
              <label className="chip">
                Metric{" "}
                <select
                  aria-label="Metric"
                  value={s.metric}
                  onChange={(e) =>
                    s.setMetric(e.target.value as "abs" | "signed")
                  }
                >
                  <option value="abs">|value|</option>
                  <option
                    value="signed"
                    disabled={!summary.coverage.metrics.includes("signed")}
                  >
                    signed value
                  </option>
                </select>
              </label>
              <label className="chip">
                Transform{" "}
                <select
                  aria-label="Colour transform"
                  value={s.transform}
                  onChange={(e) => s.setTransform(e.target.value as Transform)}
                >
                  <option value="symlog">symlog</option>
                  <option value="linear">linear</option>
                  <option value="percentile">percentile</option>
                </select>
              </label>
              <button
                type="button"
                className={`chip${shared ? " active" : ""}`}
                aria-pressed={shared}
                onClick={s.toggleCompareLayers}
              >
                Compare layers
              </button>
              {s.view === "brain" ? (
                <LoadMap onMap={s.setMap} onStatus={s.setMapStatus} />
              ) : null}
              {s.view === "brain" && s.map ? (
                <label className="chip">
                  Show block{" "}
                  <select
                    aria-label="Show block"
                    value={shownBlock === null ? "" : String(shownBlock)}
                    onChange={(e) =>
                      setShowBlock(
                        e.target.value === "" ? null : Number(e.target.value),
                      )
                    }
                  >
                    <option value="">All blocks</option>
                    {s.map.model.widths.map((w, l) =>
                      w ? (
                        <option key={l} value={String(l)}>
                          {blockName(l)}
                        </option>
                      ) : null,
                    )}
                  </select>
                </label>
              ) : null}
              {s.view === "brain" && s.map ? (
                <label className="chip part-select">
                  Part{" "}
                  <select
                    aria-label="Part"
                    value={pinnedPart === null ? "" : String(pinnedPart)}
                    onChange={(e) =>
                      setPinnedPart(
                        e.target.value === "" ? null : Number(e.target.value),
                      )
                    }
                  >
                    <option value="">All parts</option>
                    {s.map.parts.map((p) =>
                      p.size > 0 ? (
                        <option key={p.id} value={String(p.id)}>
                          {partLabel(p)}
                        </option>
                      ) : null,
                    )}
                  </select>
                </label>
              ) : null}
              {s.view === "brain" && s.mapStatus ? (
                <span
                  className="chip map-status"
                  role="status"
                  aria-label="Map status"
                >
                  {s.mapStatus}
                </span>
              ) : null}
              {s.view === "overview" ? (
                <button
                  type="button"
                  className={`chip${s.dimTemplates ? "" : " active"}`}
                  aria-pressed={!s.dimTemplates}
                  onClick={s.toggleDimTemplates}
                >
                  Show template tokens at full strength
                </button>
              ) : null}
            </div>
            {/* Kept on one line: the chips on the left wrap first. */}
            <div className="toolbar-end">
              <ViewSwitcher view={s.view} onChange={s.setView} />
              <button
                type="button"
                className="icon-btn"
                aria-label="Zoom in"
                onClick={() => s.camCommand("zoomIn")}
              >
                +
              </button>
              <button
                type="button"
                className="icon-btn"
                aria-label="Zoom out"
                onClick={() => s.camCommand("zoomOut")}
              >
                −
              </button>
              <button
                type="button"
                className="btn small"
                onClick={() => s.camCommand("fit")}
              >
                Fit
              </button>
            </div>
          </div>
          <ViewCaption view={s.view} probeCount={s.map?.probe_set.count} />
          <div className="canvas-wrap">
            <div
              className="atlas-slot"
              style={{ display: s.view === "brain" ? "none" : undefined }}
            >
              <AtlasCanvas
                provider={provider}
                summary={summary}
                kind={kind}
                view={s.atlasView}
                active={s.view !== "brain"}
                position={s.position}
                transform={s.transform}
                palette={s.metric === "signed" ? "diverging" : "sequential"}
                scaleMode={s.scaleMode}
                dimTemplates={s.dimTemplates}
                selection={s.selection}
                onHover={s.setHover}
                onSelect={(c) => {
                  s.select(c);
                  if (c && "position" in c) s.setPosition(c.position);
                }}
                onError={fail}
                cameraCommand={s.camera}
                insets={{
                  top: s.noticeDismissed ? 0 : 52,
                  bottom: FIT_INSET_BOTTOM,
                  right: FIT_INSET_RIGHT,
                }}
              />
            </div>
            <div
              className="brain-slot"
              data-brain-slot
              style={{ display: s.view === "brain" ? undefined : "none" }}
            >
              <BrainCanvas
                provider={provider}
                summary={summary}
                kind={kind}
                active={s.view === "brain"}
                position={s.position}
                transform={s.transform}
                palette={s.metric === "signed" ? "diverging" : "sequential"}
                scaleMode={s.scaleMode}
                // Colour parity with Neurons, whose tiles never dim template tokens.
                dimTemplates={false}
                selection={s.selection}
                cameraCommand={s.camera}
                onHover={s.setHover}
                onSelect={s.select}
                onOpenNeuron={(c) => {
                  s.select(c);
                  s.camCommand("focus", c);
                }}
                onOpenLayer={(layer) =>
                  s.camCommand("focus", { layer, unit: 0 })
                }
                onUnavailable={() => s.setView("overview")}
                map={s.map}
                showBlock={shownBlock}
                pinnedPart={pinnedPart}
                onPinPart={setPinnedPart}
              />
            </div>
            {!s.noticeDismissed ? (
              <div className="notice">
                <span>
                  Shows recorded activations, not explanations or causes.
                </span>
                <button
                  type="button"
                  className="icon-btn"
                  aria-label="Dismiss notice"
                  onClick={s.dismissNotice}
                >
                  ×
                </button>
              </div>
            ) : null}
            {unrecorded ? (
              <div className="not-recorded-card">
                <b>Not recorded.</b>{" "}
                <span className="muted">{NOT_RECORDED_NOTE}</span>
              </div>
            ) : null}
            {s.hover ? (
              <HoverCard
                provider={provider}
                summary={summary}
                kind={kind}
                position={s.position}
                hover={s.hover}
                map={s.map}
              />
            ) : null}
            <LegendChip
              summary={summary}
              kind={kind}
              layer={legendLayer}
              transform={s.transform}
              shared={shared}
              view={s.view === "brain" ? "brain" : s.atlasView}
            />
          </div>
        </main>
        {s.rightOpen ? (
          <aside className="sidebar right" aria-label="Inspector">
            <Inspector
              provider={provider}
              summary={summary}
              kind={kind}
              selection={s.selection}
              position={s.position}
              metric={s.metric}
              transform={s.transform}
              shared={shared}
              onGoTo={s.setPosition}
              map={s.map}
            />
          </aside>
        ) : null}
      </div>
      <TokenTimeline
        summary={summary}
        position={s.position}
        playing={s.playing}
        speed={s.speed}
        onPosition={s.setPosition}
        onStep={s.step}
        onTogglePlay={s.togglePlay}
        onSpeed={s.setSpeed}
      />
      <StatusBar verification={verification} sizeBytes={source.blob.size} />
    </div>
  );
}
