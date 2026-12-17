import { useCallback, useEffect, useRef, useState } from "react";
import {
  cancelRun,
  estimateMap,
  getMapParts,
  getRun,
  LabError,
  listMaps,
  saveMapNames,
  startMap,
  type MapEstimate,
  type MapPart,
  type MapParts,
  type MapSummary,
  type ModelEntry,
} from "./api";
import { streamEvents, type LabEvent } from "./sse";

/** The active map job id survives leaving and re-entering `#/lab`. */
const MAP_KEY = "na.lab.map";
const stored = (): string | null => {
  try {
    return window.sessionStorage.getItem(MAP_KEY);
  } catch {
    return null;
  }
};
const store = (id: string | null): void => {
  try {
    if (id === null) window.sessionStorage.removeItem(MAP_KEY);
    else window.sessionStorage.setItem(MAP_KEY, id);
  } catch {
    /* best effort */
  }
};

const message = (e: unknown): string =>
  e instanceof Error ? e.message : String(e);
const mib = (b: number): string => `${(b / 1048576).toFixed(0)} MiB`;
export const duration = (s: number): string =>
  s < 90
    ? "about a minute"
    : s < 5400
      ? `about ${Math.round(s / 60)} minutes`
      : `about ${(s / 3600).toFixed(1)} hours`;

type Phase =
  | { at: "idle" }
  | { at: "estimating" }
  | { at: "preflight"; est: MapEstimate }
  | { at: "running" }
  | { at: "review"; map: MapParts }
  | { at: "cancelled" }
  | { at: "failed"; why: string };
interface Progress {
  stage: "probes" | "clustering" | "naming";
  done?: number;
  total?: number;
  k?: number;
}

export const progressText = (p: Progress | null): string =>
  p === null
    ? "starting"
    : p.stage === "probes"
      ? `probes ${p.done}/${p.total}`
      : p.stage === "clustering"
        ? `clustering k=${p.k}`
        : "naming";

interface Props {
  model: ModelEntry | null;
  /** Test hook: base of the reconnect backoff (250 ms by default). */
  reconnectBaseMs?: number;
}

export function MapPanel({ model, reconnectBaseMs }: Props) {
  const [phase, setPhase] = useState<Phase>({ at: "idle" });
  const [progress, setProgress] = useState<Progress | null>(null);
  const [saved, setSaved] = useState<MapSummary[]>([]);
  const jobId = useRef<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const mounted = useRef(true);
  const busy = useRef(false);

  const refreshSaved = useCallback(async () => {
    try {
      const list = await listMaps();
      if (mounted.current) setSaved(list);
    } catch {
      /* the list is a convenience */
    }
  }, []);

  const openReview = useCallback(async (file: string) => {
    try {
      const map = await getMapParts(file);
      if (mounted.current) setPhase({ at: "review", map });
    } catch (e) {
      if (mounted.current) setPhase({ at: "failed", why: message(e) });
    }
  }, []);

  const follow = useCallback(
    async (id: string, lastId = 0) => {
      abort.current?.abort();
      const ctl = new AbortController();
      abort.current = ctl;
      let file: string | null = null;
      let failure: string | null = null;
      let state: string | null = null;
      const onEvent = (e: LabEvent) => {
        if (!mounted.current) return;
        if (e.type === "progress") setProgress(e.data as Progress);
        else if (e.type === "error") failure = String(e.data.message);
        else if (e.type === "complete") file = String(e.data.map);
        else if (e.type === "phase") state = String(e.data.state);
      };
      try {
        await streamEvents(id, {
          lastEventId: lastId,
          signal: ctl.signal,
          baseDelayMs: reconnectBaseMs,
          onEvent,
        });
      } catch (e) {
        if (ctl.signal.aborted || !mounted.current) return;
        setPhase({ at: "failed", why: message(e) });
        return;
      }
      if (ctl.signal.aborted || !mounted.current) return;
      store(null);
      if (file !== null) {
        void refreshSaved();
        await openReview(file);
      } else if (state === "cancelled") setPhase({ at: "cancelled" });
      else setPhase({ at: "failed", why: failure ?? "The mapping failed." });
    },
    [openReview, reconnectBaseMs, refreshSaved],
  );

  useEffect(() => {
    mounted.current = true;
    void refreshSaved();
    const id = stored();
    let live = true;
    if (id) {
      getRun(id).then(
        (run) => {
          if (!live) return;
          if (run.kind !== "map") return store(null);
          jobId.current = id;
          if (run.state === "complete" && run.file) {
            store(null);
            void openReview(run.file);
          } else if (run.state === "complete") store(null);
          else if (run.state === "cancelled") {
            store(null);
            setPhase({ at: "cancelled" });
          } else if (run.state === "failed") {
            store(null);
            setPhase({
              at: "failed",
              why: run.error?.message ?? "The mapping failed.",
            });
          } else {
            setPhase({ at: "running" });
            void follow(id);
          }
        },
        (e) => {
          if (e instanceof LabError && e.status === 404) store(null);
        },
      );
    }
    return () => {
      live = false;
      mounted.current = false;
      abort.current?.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const preflight = async () => {
    if (!model) return;
    setPhase({ at: "estimating" });
    try {
      const est = await estimateMap(model.id);
      if (mounted.current) setPhase({ at: "preflight", est });
    } catch (e) {
      if (mounted.current) setPhase({ at: "failed", why: message(e) });
    }
  };

  const start = async () => {
    if (!model || busy.current) return;
    busy.current = true;
    setProgress(null);
    setPhase({ at: "running" });
    try {
      const { id } = await startMap(model.id);
      jobId.current = id;
      store(id);
      void follow(id);
    } catch (e) {
      setPhase({
        at: "failed",
        why:
          e instanceof LabError && e.error === "busy"
            ? "Another job is already running. Wait for it to finish or cancel it."
            : message(e),
      });
    } finally {
      busy.current = false;
    }
  };

  const cancel = async () => {
    if (!jobId.current) return;
    try {
      await cancelRun(jobId.current);
    } catch (e) {
      setPhase({ at: "failed", why: message(e) });
    }
  };

  const leave = () => {
    abort.current?.abort();
    jobId.current = null;
    store(null);
    setPhase({ at: "idle" });
    void refreshSaved();
  };

  return (
    <section className="lab-panel lab-map" aria-label="Map this model">
      <h2>Map this model</h2>
      {phase.at === "review" ? (
        <ReviewScreen
          map={phase.map}
          onSaved={(map) => setPhase({ at: "review", map })}
          onDone={leave}
        />
      ) : (
        <>
          <p className="lab-muted small">
            Finds the parts of this model&apos;s neurons by running a fixed set
            of probe prompts, then groups neurons that fire together. Nothing
            leaves this computer.
          </p>
          {phase.at === "idle" ||
          phase.at === "cancelled" ||
          phase.at === "failed" ? (
            <>
              {phase.at === "cancelled" ? (
                <p>
                  Mapping cancelled. No map is saved; finished probes are kept
                  so a later run picks up where it stopped.
                </p>
              ) : null}
              {phase.at === "failed" ? (
                <p className="lab-alert" role="alert">
                  {phase.why}
                </p>
              ) : null}
              <div className="lab-row">
                <button
                  type="button"
                  className="lab-btn"
                  disabled={!model}
                  onClick={() => void preflight()}
                >
                  Map this model
                </button>
              </div>
            </>
          ) : null}
          {phase.at === "estimating" ? (
            <p className="lab-muted small">Estimating…</p>
          ) : null}
          {phase.at === "preflight" ? (
            <>
              <p>
                Mapping {model?.label ?? "this model"} needs up to{" "}
                {mib(phase.est.bytes)} of disk while it runs. Rough estimate:{" "}
                {duration(phase.est.seconds)}. You can cancel and resume later.
              </p>
              <div className="lab-row">
                <button
                  type="button"
                  className="lab-btn primary"
                  onClick={() => void start()}
                >
                  Start mapping
                </button>
                <button type="button" className="lab-btn" onClick={leave}>
                  Not now
                </button>
              </div>
            </>
          ) : null}
          {phase.at === "running" ? (
            <>
              <div className="lab-steps" role="status" aria-label="Mapping">
                <span className="lab-step on">{progressText(progress)}</span>
              </div>
              <div className="lab-row">
                <button
                  type="button"
                  className="lab-btn"
                  onClick={() => void cancel()}
                >
                  Cancel mapping
                </button>
              </div>
            </>
          ) : null}
          {saved.length > 0 && phase.at !== "running" ? (
            <div className="lab-maps">
              <span className="lab-label">Saved maps</span>
              {saved.map((m) => (
                <div key={m.file} className="lab-line">
                  <span>
                    {m.file} · {m.parts} parts ·{" "}
                    {m.reviewed ? "reviewed" : "not reviewed"}
                  </span>
                  <button
                    type="button"
                    className="lab-btn"
                    onClick={() => void openReview(m.file)}
                  >
                    Review {m.file}
                  </button>
                </div>
              ))}
            </div>
          ) : null}
        </>
      )}
    </section>
  );
}

const shown = (p: MapPart): string => p.name ?? p.auto_name;

interface ReviewProps {
  map: MapParts;
  onSaved: (map: MapParts) => void;
  onDone: () => void;
}

export function ReviewScreen({ map, onSaved, onDone }: ReviewProps) {
  const [edits, setEdits] = useState<Record<number, string>>({});
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const value = (p: MapPart): string => edits[p.id] ?? shown(p);
  const changed = map.parts.filter(
    (p) => edits[p.id] !== undefined && edits[p.id] !== shown(p),
  );
  const blank = changed.some((p) => !edits[p.id]!.trim());

  const save = async (approveAll: boolean) => {
    setSaving(true);
    setError(null);
    try {
      const names: Record<string, string> = {};
      for (const p of changed) names[String(p.id)] = edits[p.id]!.trim();
      const next = await saveMapNames(map.file, names, approveAll);
      setEdits({});
      onSaved({ ...map, parts: next.parts, reviewed: next.reviewed });
    } catch (e) {
      setError(message(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="lab-review">
      <p className="lab-muted small">
        {map.file}: {map.parts.length} parts. Names are guesses from the probe
        prompts. Edit any name, then Save, or Approve all to keep the auto
        names.
      </p>
      <ol className="lab-parts">
        {map.parts.map((p) => (
          <li key={p.id} className="lab-part">
            <div className="lab-part-head">
              <label className="lab-label" htmlFor={`part-${p.id}`}>
                Name for part {p.id}
              </label>
              <input
                id={`part-${p.id}`}
                className="lab-input"
                value={value(p)}
                maxLength={200}
                disabled={saving}
                onChange={(e) =>
                  setEdits((m) => ({ ...m, [p.id]: e.target.value }))
                }
              />
              {p.reviewed ? (
                <span className="lab-badge ok">reviewed</span>
              ) : (
                <span className="lab-badge">auto: {p.auto_name}</span>
              )}
            </div>
            <div className="lab-muted small">
              {p.size.toLocaleString("en-US")} neurons
            </div>
            <div className="small">
              <span className="lab-muted">Top tokens: </span>
              {p.top_tokens.length > 0
                ? p.top_tokens.map((t) => JSON.stringify(t)).join(", ")
                : "none"}
            </div>
            <ul className="lab-prompts small">
              {p.top_prompts.slice(0, 3).map((t) => (
                <li key={t.id}>{t.prompt}</li>
              ))}
            </ul>
          </li>
        ))}
      </ol>
      {error ? (
        <p className="lab-alert" role="alert">
          {error}
        </p>
      ) : null}
      <div className="lab-row">
        <button
          type="button"
          className="lab-btn"
          disabled={saving}
          onClick={() => void save(true)}
        >
          Approve all
        </button>
        <button
          type="button"
          className="lab-btn primary"
          disabled={saving || changed.length === 0 || blank}
          onClick={() => void save(false)}
        >
          Save
        </button>
        <button
          type="button"
          className="lab-btn"
          disabled={saving}
          onClick={onDone}
        >
          Done
        </button>
      </div>
      {map.reviewed ? (
        <p className="lab-muted small">Every part is reviewed.</p>
      ) : null}
    </div>
  );
}
