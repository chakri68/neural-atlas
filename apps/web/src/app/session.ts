/**
 * The one open recording. Holds the provider, the summary and the original Blob (for Export),
 * closes the previous provider whenever a new recording opens, and routes to `#/view`.
 * Every failure becomes `{status: "error"}` with the exact user message.
 */
import { useSyncExternalStore } from "react";
import { cachedFetch } from "./fileCache";
import { withViewTransition } from "./motion";
import { NatlasError, invalid } from "../trace/errors";
import {
  ArchiveTraceProvider,
  ensureWorkerScript,
  type TraceProvider,
  type TraceSummary,
} from "../trace/provider";

export type OpenSource =
  /** `lab` marks a recording just captured by the local lab (the workspace reminds about privacy). */
  | { file: File; lab?: boolean }
  /** `note` is the gallery licence note, shown in the workspace top bar. */
  | {
      url: string;
      name: string;
      note?: string;
      /** Key under which the file is saved in the browser; absent means it is never saved. */
      sha256?: string;
      /** The recording's map, found beside it on this site. */
      map?: MapSource;
    };

/** Where an example's map is served, and the sha256 it is saved under. */
export interface MapSource {
  url: string;
  sha256: string | null;
}

export type Session =
  | { status: "idle" }
  | {
      status: "loading";
      name: string;
      /** 0..1 when the size is known, otherwise null (indeterminate). */
      progress: number | null;
    }
  | {
      status: "open";
      provider: TraceProvider;
      summary: TraceSummary;
      source: { blob: Blob; name: string };
      note?: string;
      fromLab?: boolean;
      mapSource?: MapSource;
    }
  | { status: "error"; name: string; message: string; details: string[] };

let state: Session = { status: "idle" };
let provider: TraceProvider | null = null;
let abort: AbortController | null = null;
let generation = 0;
let makeProvider: () => TraceProvider = () => new ArchiveTraceProvider();
const listeners = new Set<() => void>();

let seq = 0;
function set(next: Session) {
  seq++;
  state = next;
  for (const l of [...listeners]) l();
}

/**
 * Screen switches (landing, loading, workspace, error) animate; callable from non-render code
 * and from effects (the browser applies the update in a later task).
 * A deferred update never overwrites newer state: it is skipped if anything was set since it was
 * requested, while the route change (`after`) still applies if its open was not superseded.
 */
function switchScreen(mine: number, next: Session, after?: () => void): void {
  const requested = seq;
  withViewTransition(() => {
    if (mine !== generation) return;
    if (seq === requested) set(next);
    after?.();
  });
}

/** Moves to `#/view` and tells the app at once, so the route renders in the same update. */
function goToView(): void {
  if (window.location.hash === "#/view") return;
  window.location.hash = "#/view";
  window.dispatchEvent(new HashChangeEvent("hashchange"));
}

export const getSession = (): Session => state;
export function subscribe(l: () => void): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}
export const useSession = (): Session =>
  useSyncExternalStore(subscribe, getSession, getSession);

/** Test hook: replaces how providers are created (the browser one needs a real Worker). */
export function setProviderFactory(f: () => TraceProvider): void {
  makeProvider = f;
}

function teardown() {
  abort?.abort();
  abort = null;
  provider?.close();
  provider = null;
}

/** Closes the recording (terminating its worker) and returns to the idle state. */
export function closeSession(): void {
  generation++;
  teardown();
  setToast(null);
  if (state.status !== "idle") set({ status: "idle" });
}

/** Cancels an in-flight download or open and goes back to the landing page. */
export function cancelOpen(): void {
  closeSession();
}

const NATLAS_RE = /\.natlas$/i;

function describeError(e: unknown): {
  message: string;
  details: string[];
} {
  if (e instanceof NatlasError)
    return { message: e.userMessage, details: e.details };
  const err = invalid();
  return {
    message: err.userMessage,
    details: [e instanceof Error ? e.message : String(e)],
  };
}

export const isAbort = (e: unknown): boolean =>
  (e as { name?: string } | null)?.name === "AbortError";

/**
 * Stops rendering and shows the error screen (also used by the workspace on damaged chunks).
 * Aborts and errors from a provider that is no longer the current one are ignored.
 */
export function failSession(
  e: unknown,
  name?: string,
  from?: TraceProvider,
): void {
  if (isAbort(e)) return;
  if (from && from !== provider) return;
  generation++;
  const keep =
    name ?? (state.status === "open" ? state.source.name : "recording");
  teardown();
  switchScreen(
    generation,
    { status: "error", name: keep, ...describeError(e) },
    goToView,
  );
}

function checkSameOrigin(url: string): URL {
  let u: URL;
  try {
    u = new URL(url, window.location.href);
  } catch {
    throw invalid(`not a valid URL: ${url}`);
  }
  if (u.origin !== window.location.origin)
    throw invalid(`recordings can only be loaded from this site: ${u.origin}`);
  return u;
}

export async function download(
  url: string,
  signal: AbortSignal,
  onProgress: (p: number | null) => void,
): Promise<Blob> {
  const u = checkSameOrigin(url);
  const res = await fetch(u.href, {
    signal,
    credentials: "omit",
    redirect: "error",
  });
  if (res.url) checkSameOrigin(res.url);
  if (!res.ok) throw invalid(`download failed: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const body = res.body;
  if (!body) return res.blob();
  const reader = body.getReader();
  const parts: Uint8Array<ArrayBuffer>[] = [];
  let got = 0;
  onProgress(total ? 0 : null);
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value as Uint8Array<ArrayBuffer>);
    got += value.byteLength;
    onProgress(total ? Math.min(got / total, 1) : null);
  }
  return new Blob(parts, { type: "application/octet-stream" });
}

export const ONLY_NATLAS = "Only .natlas recordings can be opened.";
let toast: string | null = null;
const toastListeners = new Set<() => void>();
const setToast = (t: string | null) => {
  toast = t;
  for (const l of [...toastListeners]) l();
};
export const getToast = (): string | null => toast;
export const dismissToast = (): void => setToast(null);
export const useToast = (): string | null =>
  useSyncExternalStore(
    (l) => {
      toastListeners.add(l);
      return () => toastListeners.delete(l);
    },
    getToast,
    getToast,
  );

export async function openRecording(source: OpenSource): Promise<void> {
  const name = "file" in source ? source.file.name : source.name;
  // Validate before touching the session: a stray file must not destroy an open workspace.
  if ("file" in source && !NATLAS_RE.test(name)) {
    if (state.status === "open") {
      setToast(ONLY_NATLAS);
      return;
    }
    failSession(invalid("only .natlas files can be opened"), name);
    return;
  }
  setToast(null);
  const mine = ++generation;
  teardown();
  const ctl = new AbortController();
  abort = ctl;
  // The route changes in the same update: a deferred session must not meet `#/view` while idle.
  switchScreen(mine, { status: "loading", name, progress: null }, goToView);
  let next: TraceProvider | null = null;
  try {
    let blob: Blob;
    if ("file" in source) {
      blob = source.file;
    } else {
      const get = () =>
        download(source.url, ctl.signal, (progress) => {
          if (mine === generation) set({ status: "loading", name, progress });
        });
      blob = source.sha256
        ? (await cachedFetch(source.sha256, get)).blob
        : await get();
    }
    if (mine !== generation) return;
    await ensureWorkerScript();
    if (mine !== generation) return;
    next = makeProvider();
    provider = next;
    const summary = await next.open(blob, name);
    if (mine !== generation) {
      next.close();
      return;
    }
    switchScreen(mine, {
      status: "open",
      provider: next,
      summary,
      source: { blob, name: "file" in source ? source.file.name : name },
      ...("note" in source && source.note ? { note: source.note } : {}),
      ...("lab" in source && source.lab ? { fromLab: true } : {}),
      ...("map" in source && source.map ? { mapSource: source.map } : {}),
    });
  } catch (e) {
    if (mine !== generation) {
      next?.close();
      return;
    }
    failSession(e, name);
  }
}

/** Downloads the original bytes, unchanged, under the original file name. */
export function exportRecording(): void {
  if (state.status !== "open") return;
  downloadBlob(state.source.blob, state.source.name);
}

/**
 * Triggers a download. The anchor is attached while it is clicked and the object URL is revoked
 * late, because Firefox and Safari can cancel or empty a download that is revoked immediately.
 */
export function downloadBlob(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
