import { useCallback, useEffect, useRef, useState } from "react";
import { openRecording } from "../app/session";
import { PRIVACY_NOTE } from "../app/privacy";
import { tokenText } from "../workspace/tokenText";
import {
  cancelRun,
  estimate as estimateApi,
  fetchSnapshot,
  getCapabilities,
  getRun,
  listModels,
  prepareModel,
  startRun,
  LabError,
  type Capabilities,
  type Estimate,
  type ModelEntry,
  type RunRequest,
  type RunState,
} from "./api";
import { MapPanel } from "./MapPanel";
import { streamEvents, type LabEvent } from "./sse";
import "./lab.css";

const NEW_TOKENS = [32, 64, 128];
const STEPS = [
  "ready",
  "loading model",
  "reading prompt",
  "generating",
  "saving",
] as const;
const STEP_OF: Partial<Record<RunState, number>> = {
  queued: 1,
  loading: 1,
  prefill: 2,
  decoding: 3,
  finalizing: 4,
};
const PROFILE_DESC: Record<string, string> = {
  standard:
    "All MLP neurons, every token, float16, top-10 predictions. Recommended.",
  detailed: "float32 storage, top-10 predictions. Larger and slower.",
  compact: "A smaller recording with fewer layers.",
};

/** The active run id (never the token) survives leaving and re-entering `#/lab`. */
const RUN_KEY = "na.lab.run";
const storedRun = (): string | null => {
  try {
    return window.sessionStorage.getItem(RUN_KEY);
  } catch {
    return null;
  }
};
const storeRun = (id: string | null): void => {
  try {
    if (id === null) window.sessionStorage.removeItem(RUN_KEY);
    else window.sessionStorage.setItem(RUN_KEY, id);
  } catch {
    /* storage unavailable: reattach is best-effort */
  }
};
const TERMINAL: RunState[] = ["complete", "cancelled", "failed"];

const mib = (b: number): string => `${(b / 1048576).toFixed(1)} MiB`;
const message = (e: unknown): string =>
  e instanceof LabError
    ? e.message
    : e instanceof Error
      ? e.message
      : String(e);

type Status =
  | "idle"
  | "running"
  | "ready"
  | "opening"
  | "download_failed"
  | "cancelled"
  | "failed"
  | "lost";

interface Props {
  /** Test hook: base of the reconnect backoff (250 ms by default). */
  reconnectBaseMs?: number;
}

export function LabPage({ reconnectBaseMs }: Props) {
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const [models, setModels] = useState<ModelEntry[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [modelId, setModelId] = useState<string | null>(null);
  const [prompt, setPrompt] = useState("");
  const [profile, setProfile] = useState("standard");
  const [maxNew, setMaxNew] = useState(64);

  const [est, setEst] = useState<Estimate | null>(null);
  const [estError, setEstError] = useState<string | null>(null);
  const estCounter = useRef(0);
  const estAbort = useRef<AbortController | null>(null);
  const starting = useRef(false);

  const [status, setStatus] = useState<Status>("idle");
  const [stage, setStage] = useState<RunState | null>(null);
  const [pieces, setPieces] = useState<string[]>([]);
  const [progress, setProgress] = useState<{
    done: number;
    total: number;
  } | null>(null);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [failure, setFailure] = useState<string | null>(null);
  const runId = useRef<string | null>(null);
  const lastId = useRef(0);
  const abort = useRef<AbortController | null>(null);
  const mounted = useRef(true);

  const [repo, setRepo] = useState("");
  const [confirming, setConfirming] = useState(false);
  const [preparing, setPreparing] = useState(false);
  const [prepError, setPrepError] = useState<string | null>(null);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      abort.current?.abort();
    };
  }, []);

  useEffect(() => {
    let live = true;
    Promise.all([getCapabilities(), listModels()]).then(
      ([c, m]) => {
        if (!live) return;
        setCaps(c);
        setModels(m);
        setModelId((cur) => cur ?? m.find((x) => x.usable)?.id ?? null);
      },
      (e) => live && setLoadError(message(e)),
    );
    return () => {
      live = false;
    };
  }, []);

  const limit = caps?.limits.max_prompt_tokens ?? 256;
  const model = models?.find((m) => m.id === modelId && m.usable) ?? null;
  const request = useCallback(
    (): RunRequest | null =>
      model && prompt.trim()
        ? { model_id: model.id, prompt, max_new_tokens: maxNew, profile }
        : null,
    [model, prompt, maxNew, profile],
  );

  const runEstimate = useCallback(async () => {
    const req = request();
    const mine = ++estCounter.current;
    estAbort.current?.abort();
    const ctl = new AbortController();
    estAbort.current = ctl;
    if (!req) {
      setEst(null);
      setEstError(null);
      return;
    }
    try {
      const r = await estimateApi(req, ctl.signal);
      if (mine !== estCounter.current) return; // stale
      setEst(r);
      setEstError(null);
    } catch (e) {
      if (mine !== estCounter.current) return;
      setEst(null);
      setEstError(message(e));
    }
  }, [request]);

  // Live token count: debounced 300 ms, only for a usable model and a non-empty prompt.
  useEffect(() => {
    if (!request()) {
      estCounter.current++;
      estAbort.current?.abort();
      setEst(null);
      setEstError(null);
      return;
    }
    const t = setTimeout(() => void runEstimate(), 300);
    return () => clearTimeout(t);
  }, [request, runEstimate]);

  const handle = (e: LabEvent, done: { complete: boolean }) => {
    lastId.current = e.id;
    if (!mounted.current) return;
    switch (e.type) {
      case "phase": {
        const s = e.data.state as RunState;
        setStage(s);
        if (s === "cancelled") setStatus("cancelled");
        else if (s === "failed") {
          setStatus("failed");
          setFailure((f) => f ?? "The capture failed.");
        }
        break;
      }
      case "token":
        if (e.data.phase === "generated")
          setPieces((p) => [...p, String(e.data.piece)]);
        break;
      case "progress":
        setProgress({ done: e.data.done, total: e.data.total });
        break;
      case "warning":
        setWarnings((w) => [...w, String(e.data.message)]);
        break;
      case "error":
        setFailure(String(e.data.message));
        break;
      case "complete":
        done.complete = true;
        break;
    }
  };

  const openFromRun = useCallback(async (id: string) => {
    setStatus("opening");
    let snap: { blob: Blob; filename: string };
    try {
      snap = await fetchSnapshot(id);
    } catch {
      if (mounted.current) setStatus("download_failed");
      return;
    }
    if (!mounted.current) return;
    storeRun(null);
    await openRecording({
      file: new File([snap.blob], snap.filename),
      lab: true,
    });
  }, []);

  const follow = useCallback(
    async (id: string) => {
      abort.current?.abort();
      const ctl = new AbortController();
      abort.current = ctl;
      setStatus((s) => (s === "lost" ? "running" : s));
      const done = { complete: false };
      try {
        await streamEvents(id, {
          lastEventId: lastId.current,
          signal: ctl.signal,
          baseDelayMs: reconnectBaseMs,
          onEvent: (e) => handle(e, done),
        });
        if (ctl.signal.aborted || !mounted.current) return;
        if (done.complete) await openFromRun(id);
      } catch (e) {
        if (ctl.signal.aborted || !mounted.current) return;
        if (e instanceof LabError && e.error === "connection_lost")
          setStatus("lost");
        else {
          setFailure(message(e));
          setStatus("failed");
        }
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [reconnectBaseMs, openFromRun],
  );

  const start = async () => {
    const req = request();
    if (
      !req ||
      starting.current ||
      status === "running" ||
      status === "opening"
    )
      return;
    starting.current = true;
    setPieces([]);
    setProgress(null);
    setWarnings([]);
    setFailure(null);
    setStage("queued");
    setStatus("running");
    lastId.current = 0;
    try {
      const { id } = await startRun(req);
      runId.current = id;
      storeRun(id);
      void follow(id);
    } catch (e) {
      setFailure(
        e instanceof LabError && e.error === "busy" && storedRun() === null
          ? "Another job is already running in another tab."
          : message(e),
      );
      setStatus("failed");
    } finally {
      starting.current = false;
    }
  };

  const cancel = async () => {
    if (!runId.current) return;
    try {
      await cancelRun(runId.current);
    } catch (e) {
      setFailure(message(e));
    }
  };

  const reset = () => {
    abort.current?.abort();
    runId.current = null;
    storeRun(null);
    setStatus("idle");
    setStage(null);
    setPieces([]);
    setProgress(null);
    setFailure(null);
  };

  const prepare = async () => {
    setPreparing(true);
    setPrepError(null);
    try {
      const entry = await prepareModel(repo.trim());
      const list = await listModels();
      setModels(list);
      if (entry.usable) setModelId(entry.id);
      setConfirming(false);
      setRepo("");
    } catch (e) {
      setPrepError(message(e));
    } finally {
      setPreparing(false);
    }
  };

  // Coming back to the page: pick up the run that was active when it was left.
  useEffect(() => {
    const id = storedRun();
    if (!id) return;
    let live = true;
    getRun(id).then(
      (run) => {
        if (!live) return;
        const r = run.request;
        if (run.kind !== "capture" || r === null) return storeRun(null);
        runId.current = id;
        setModelId(r.model_id);
        setPrompt(r.prompt);
        setProfile(r.profile);
        setMaxNew(r.max_new_tokens);
        if (!TERMINAL.includes(run.state)) {
          lastId.current = 0;
          setStage(run.state);
          setStatus("running");
          void follow(id);
        } else if (run.state === "complete") setStatus("ready");
        else if (run.state === "cancelled") setStatus("cancelled");
        else {
          setFailure(run.error?.message ?? "The capture failed.");
          setStatus("failed");
        }
      },
      (e) => {
        if (!live) return;
        if (e instanceof LabError && e.status === 404) storeRun(null);
        else setLoadError(message(e));
      },
    );
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const busy = status === "running" || status === "opening";
  const step = status === "idle" ? 0 : (stage && STEP_OF[stage]) || 0;
  const over = est !== null && est.prompt_tokens > limit;
  const layerSum = est ? est.per_layer_bytes.reduce((a, b) => a + b, 0) : 0;
  const profiles = caps?.profiles ?? [];

  return (
    <div className="lab">
      <header className="lab-header">
        <a className="lab-brand" href="#/">
          NEURAL ATLAS
        </a>
        <span className="lab-muted">/ local lab</span>
        <span className="lab-conn">
          <span className="lab-dot" />
          Local runtime connected
          {caps ? ` · ${caps.devices[0]?.toUpperCase() ?? "CPU"}` : ""}
        </span>
        <a href="#/docs/local-lab">Docs</a>
      </header>
      <main className="lab-main">
        <div className="lab-intro">
          <h1>Run your own model</h1>
          <p className="lab-muted">
            Runs entirely on this computer. When it finishes you get a{" "}
            <code>.natlas</code> recording that opens in the same atlas — and in
            the hosted viewer, without Python.
          </p>
        </div>
        {loadError ? (
          <p className="lab-alert" role="alert">
            {loadError}
          </p>
        ) : null}
        <div className="lab-cols">
          <form className="lab-form" onSubmit={(e) => e.preventDefault()}>
            <fieldset className="lab-field" disabled={busy}>
              <legend className="lab-label">Model</legend>
              {models === null ? (
                <span className="lab-muted">Loading models…</span>
              ) : models.length === 0 ? (
                <span className="lab-muted">
                  No models found. Start the server with --models-root, or
                  download one below.
                </span>
              ) : (
                <div className="lab-models">
                  {models.map((m) => (
                    <label
                      key={m.id}
                      className={`lab-model${m.usable ? "" : " off"}${m.id === modelId ? " on" : ""}`}
                    >
                      <input
                        type="radio"
                        name="model"
                        checked={m.id === modelId}
                        disabled={!m.usable}
                        onChange={() => setModelId(m.id)}
                      />
                      {m.usable ? (
                        <span>
                          {m.label} · {m.family} · {m.num_layers} layers ·{" "}
                          {mib(m.size_bytes)}
                        </span>
                      ) : (
                        <span>
                          {m.label}
                          <span className="lab-reason"> — {m.reason}</span>
                        </span>
                      )}
                    </label>
                  ))}
                </div>
              )}
              <span className="lab-muted small">
                Only tested architectures are listed. Downloads happen only when
                you ask.
              </span>
              <details className="lab-dl">
                <summary>Download a model…</summary>
                <label className="lab-label" htmlFor="lab-repo">
                  Repository id
                </label>
                <input
                  id="lab-repo"
                  className="lab-input"
                  value={repo}
                  placeholder="org/model-name"
                  onChange={(e) => {
                    setRepo(e.target.value);
                    setConfirming(false);
                  }}
                />
                {confirming ? (
                  <div className="lab-confirm">
                    <span>
                      This downloads the model&apos;s files from Hugging Face to
                      this computer.
                    </span>
                    <div className="lab-row">
                      <button
                        type="button"
                        className="lab-btn primary"
                        disabled={preparing}
                        onClick={() => void prepare()}
                      >
                        {preparing ? "Downloading…" : "Download"}
                      </button>
                      <button
                        type="button"
                        className="lab-btn"
                        disabled={preparing}
                        onClick={() => setConfirming(false)}
                      >
                        Not now
                      </button>
                    </div>
                  </div>
                ) : (
                  <button
                    type="button"
                    className="lab-btn"
                    disabled={!repo.trim()}
                    onClick={() => setConfirming(true)}
                  >
                    Download…
                  </button>
                )}
                {prepError ? (
                  <p className="lab-alert" role="alert">
                    {prepError}
                  </p>
                ) : null}
              </details>
            </fieldset>

            <div className="lab-field">
              <label className="lab-label" htmlFor="lab-prompt">
                Prompt
              </label>
              <textarea
                id="lab-prompt"
                className="lab-input"
                rows={4}
                value={prompt}
                disabled={busy}
                onChange={(e) => setPrompt(e.target.value)}
              />
              <span className={`lab-muted small${over ? " bad" : ""}`}>
                {est ? est.prompt_tokens : "—"} tokens including the chat
                template · limit {limit}
              </span>
              {estError ? (
                <span className="lab-reason small" role="alert">
                  {estError}
                </span>
              ) : null}
            </div>

            <fieldset className="lab-field" disabled={busy}>
              <legend className="lab-label">What to record</legend>
              <div className="lab-profiles">
                {profiles.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    className={`lab-opt${p.id === profile ? " on" : ""}`}
                    aria-pressed={p.id === profile}
                    disabled={!p.enabled}
                    onClick={() => setProfile(p.id)}
                  >
                    <b>{p.label}</b>
                    <span className="lab-muted small">
                      {PROFILE_DESC[p.id] ?? ""}
                    </span>
                    {p.note && (p.id !== "standard" || !p.enabled) ? (
                      <span className="lab-muted small">{p.note}</span>
                    ) : null}
                  </button>
                ))}
              </div>
            </fieldset>

            <div className="lab-row wide">
              <fieldset className="lab-field" disabled={busy}>
                <legend className="lab-label">New tokens (max)</legend>
                <div className="lab-row">
                  {NEW_TOKENS.map((n) => (
                    <button
                      key={n}
                      type="button"
                      className={`lab-chip${n === maxNew ? " on" : ""}`}
                      aria-pressed={n === maxNew}
                      onClick={() => setMaxNew(n)}
                    >
                      {n}
                    </button>
                  ))}
                </div>
              </fieldset>
              <div className="lab-field">
                <span className="lab-label">Decoding</span>
                <span className="lab-static">Greedy (deterministic)</span>
              </div>
            </div>

            <div className="lab-row">
              <button
                type="button"
                className="lab-btn primary"
                disabled={!request() || busy || over}
                onClick={() => void start()}
              >
                Start capture
              </button>
              <button
                type="button"
                className="lab-btn"
                disabled={!request() || busy}
                onClick={() => void runEstimate()}
              >
                Estimate only
              </button>
            </div>
          </form>

          <aside className="lab-side">
            <section className="lab-panel">
              <h2>Estimated recording size</h2>
              <div className="lab-line">
                <span className="lab-muted">
                  MLP neurons ({est ? est.per_layer_bytes.length : "—"} layers)
                </span>
                <span key={est ? mib(layerSum) : "none"} className="lab-est">
                  {est ? mib(layerSum) : "—"}
                </span>
              </div>
              <div className="lab-line">
                <span className="lab-muted">Residual stream: not recorded</span>
              </div>
              <div className="lab-line">
                <span className="lab-muted">
                  Zoom-out tiles (built in the viewer): 0 B — built on demand
                </span>
              </div>
              <div className="lab-line total">
                <span>Activations, up to</span>
                <span
                  key={est ? mib(est.total_bytes) : "none"}
                  className="accent lab-est"
                >
                  {est ? mib(est.total_bytes) : "—"}
                </span>
              </div>
              <span className="lab-muted small">
                The file adds a little for tokens and statistics.
              </span>
              <span className="lab-muted small">
                {est ? `For ${est.max_positions} token positions. ` : ""}
                Generation may stop early at the end-of-text token.
              </span>
            </section>

            <section className="lab-panel">
              <h2>Progress</h2>
              <div className="lab-steps" role="status">
                {STEPS.map((s, i) => (
                  <span
                    key={s}
                    className={`lab-step${i === step ? " on" : ""}`}
                    aria-current={i === step ? "step" : undefined}
                  >
                    {s}
                  </span>
                ))}
                {progress && status === "running" ? (
                  <span className="lab-muted small">
                    {progress.done} of up to {progress.total}
                  </span>
                ) : null}
              </div>
              <div className="lab-answer">
                <div aria-live="polite" aria-label="Generated answer">
                  {pieces.map((p, i) => (
                    <span key={i} className="piece">
                      {tokenText(p)}
                    </span>
                  ))}
                </div>
                {pieces.length === 0 ? (
                  <span className="lab-muted">
                    The answer will stream here as it is generated. The atlas
                    opens when the recording is saved.
                  </span>
                ) : null}
              </div>
              {warnings.map((w, i) => (
                <p key={i} className="lab-muted small">
                  {w}
                </p>
              ))}
              {status === "running" ? (
                <div className="lab-row">
                  <button
                    type="button"
                    className="lab-btn"
                    onClick={() => void cancel()}
                  >
                    Cancel
                  </button>
                </div>
              ) : null}
              {status === "opening" ? (
                <p className="lab-muted small">Opening the recording…</p>
              ) : null}
              {status === "ready" ? (
                <div className="lab-row">
                  <button
                    type="button"
                    className="lab-btn primary"
                    onClick={() =>
                      runId.current && void openFromRun(runId.current)
                    }
                  >
                    Open recording
                  </button>
                </div>
              ) : null}
              {status === "download_failed" ? (
                <>
                  <p className="lab-alert" role="alert">
                    Couldn&apos;t download the recording.
                  </p>
                  <div className="lab-row">
                    <button
                      type="button"
                      className="lab-btn"
                      onClick={() =>
                        runId.current && void openFromRun(runId.current)
                      }
                    >
                      Retry download
                    </button>
                  </div>
                </>
              ) : null}
              {status === "cancelled" ? (
                <>
                  <p>Capture cancelled — nothing was saved.</p>
                  <div className="lab-row">
                    <button type="button" className="lab-btn" onClick={reset}>
                      Start over
                    </button>
                  </div>
                </>
              ) : null}
              {status === "failed" ? (
                <>
                  <p className="lab-alert" role="alert">
                    {failure}
                  </p>
                  <div className="lab-row">
                    <button type="button" className="lab-btn" onClick={reset}>
                      Try again
                    </button>
                  </div>
                </>
              ) : null}
              {status === "lost" ? (
                <>
                  <p className="lab-alert" role="alert">
                    Lost connection to the local runtime.
                  </p>
                  <div className="lab-row">
                    <button
                      type="button"
                      className="lab-btn"
                      onClick={() =>
                        runId.current && void follow(runId.current)
                      }
                    >
                      Retry
                    </button>
                  </div>
                </>
              ) : null}
            </section>

            <MapPanel model={model} reconnectBaseMs={reconnectBaseMs} />

            <p className="lab-privacy">{PRIVACY_NOTE}</p>
          </aside>
        </div>
      </main>
    </div>
  );
}
