/** Typed client for the local lab service. Same-origin relative URLs; the token is a header. */
import { labToken } from "./labMode";

export class LabError extends Error {
  readonly error: string;
  readonly status: number | undefined;
  constructor(error: string, message: string, status?: number) {
    super(message);
    this.name = "LabError";
    this.error = error;
    this.status = status;
  }
}

export const TOKEN_HEADER = "X-Neural-Atlas-Token";
export const apiUrl = (path: string): string => `./api/v1${path}`;
export const authHeaders = (): Record<string, string> => ({
  [TOKEN_HEADER]: labToken() ?? "",
});

export type Profile = "standard" | "detailed" | "compact";
export type RunState =
  | "queued"
  | "loading"
  | "prefill"
  | "decoding"
  | "finalizing"
  | "mapping"
  | "complete"
  | "cancelled"
  | "failed";

export interface Capabilities {
  devices: string[];
  profiles: { id: string; label: string; enabled: boolean; note: string }[];
  limits: { max_new_tokens: number; max_prompt_tokens: number };
}
export interface ModelEntry {
  id: string;
  label: string;
  source: "local" | "hf";
  /** Null when config.json could not be read; the entry is then unusable. */
  architecture: string | null;
  family: string | null;
  num_layers: number | null;
  size_bytes: number;
  usable: boolean;
  reason: string | null;
}
export interface RunRequest {
  model_id: string;
  prompt: string;
  max_new_tokens: number;
  max_prompt_tokens?: number;
  profile: string;
  raw?: boolean;
}
export interface Estimate {
  prompt_tokens: number;
  max_positions: number;
  total_bytes: number;
  max_layer_bytes: number;
  per_layer_bytes: number[];
}
export interface RunInfo {
  id: string;
  kind: "capture" | "map";
  state: RunState;
  model_id: string;
  /** Null for a map job. */
  request: RunRequest | null;
  /** ISO 8601 timestamp, e.g. "2026-12-17T09:05:07+00:00". */
  created_at: string;
  file: string | null;
  error: { error: string; message: string } | null;
  /** Null until the worker has loaded the model for this run. */
  model_cached: boolean | null;
  last_event_id: number;
}

export interface MapEstimate {
  seconds: number;
  bytes: number;
}
export interface MapSummary {
  file: string;
  model_id: string;
  revision: string | null;
  parts: number;
  reviewed: boolean;
  /** Last-modified time in nanoseconds; larger is newer. */
  mtime_ns: number;
}
export interface MapPart {
  id: number;
  auto_name: string;
  /** Null until the user names the part or approves its auto name. */
  name: string | null;
  reviewed: boolean;
  size: number;
  top_prompts: { id: string; prompt: string; score: number }[];
  top_tokens: string[];
}
/** The parts of a saved map: all the review screen needs (the neuron arrays are not parsed). */
export interface MapParts {
  file: string;
  parts: MapPart[];
  reviewed: boolean;
}

export async function errorFrom(res: Response): Promise<LabError> {
  try {
    const body = (await res.json()) as { error?: string; message?: string };
    if (typeof body.error === "string")
      return new LabError(body.error, body.message ?? body.error, res.status);
  } catch {
    /* not JSON */
  }
  return new LabError(
    "http_error",
    `The local runtime returned HTTP ${res.status}.`,
    res.status,
  );
}

async function call(
  method: string,
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<Response> {
  let res: Response;
  try {
    res = await fetch(apiUrl(path), {
      method,
      headers: {
        ...authHeaders(),
        ...(body === undefined ? {} : { "Content-Type": "application/json" }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
      credentials: "same-origin",
      cache: "no-store",
      signal,
    });
  } catch (e) {
    if ((e as { name?: string } | null)?.name === "AbortError") throw e;
    throw new LabError("network", "Could not reach the local runtime.");
  }
  if (!res.ok) throw await errorFrom(res);
  return res;
}

const json = async <T>(p: Promise<Response>): Promise<T> =>
  (await p).json() as Promise<T>;

export const getCapabilities = (): Promise<Capabilities> =>
  json(call("GET", "/capabilities"));
export const listModels = (): Promise<ModelEntry[]> =>
  json(call("GET", "/models"));
export const prepareModel = (repoId: string): Promise<ModelEntry> =>
  json(
    call("POST", "/models/prepare", {
      repo_id: repoId,
      confirm_download: true,
    }),
  );
export const estimate = (
  req: RunRequest,
  signal?: AbortSignal,
): Promise<Estimate> => json(call("POST", "/runs/estimate", req, signal));
export const startRun = (
  req: RunRequest,
): Promise<{ id: string; state: RunState }> => json(call("POST", "/runs", req));
export const getRun = (id: string): Promise<RunInfo> =>
  json(call("GET", `/runs/${encodeURIComponent(id)}`));
export const cancelRun = async (id: string): Promise<void> => {
  await call("POST", `/runs/${encodeURIComponent(id)}/cancel`);
};

export const estimateMap = (
  modelId: string,
  signal?: AbortSignal,
): Promise<MapEstimate> =>
  json(call("POST", "/map/estimate", { model_id: modelId }, signal));
export const startMap = (
  modelId: string,
): Promise<{ id: string; state: RunState }> =>
  json(call("POST", "/maps", { model_id: modelId }));
export const listMaps = (): Promise<MapSummary[]> => json(call("GET", "/maps"));
export const getMapParts = async (file: string): Promise<MapParts> => {
  const doc = await json<{ parts: MapPart[] }>(
    call("GET", `/maps/${encodeURIComponent(file)}`),
  );
  return {
    file,
    parts: doc.parts,
    reviewed: doc.parts.every((p) => p.reviewed),
  };
};
/** The raw bytes of a saved map, for the viewer to validate and match. */
export const fetchMapBytes = async (
  file: string,
  signal?: AbortSignal,
): Promise<Uint8Array> =>
  new Uint8Array(
    await (
      await call("GET", `/maps/${encodeURIComponent(file)}`, undefined, signal)
    ).arrayBuffer(),
  );
export const saveMapNames = (
  file: string,
  names: Record<string, string>,
  approveAll: boolean,
): Promise<MapParts> =>
  json(
    call("PUT", `/maps/${encodeURIComponent(file)}/names`, {
      names,
      approve_all: approveAll,
    }),
  );

/** Fetched with the token header and turned into a Blob: the token never goes into a URL. */
export async function fetchSnapshot(
  id: string,
): Promise<{ blob: Blob; filename: string }> {
  const res = await call("GET", `/runs/${encodeURIComponent(id)}/snapshot`);
  const filename = safeFilename(res.headers.get("content-disposition"), id);
  return { blob: await res.blob(), filename };
}

/** Picks the file name from Content-Disposition, then makes it safe to hand to the viewer. */
export function safeFilename(cd: string | null, id: string): string {
  const fallback = `${id.replace(/[^\w-]/g, "_")}.natlas`;
  if (!cd) return fallback;
  let raw: string | null = null;
  const star = /filename\*\s*=\s*UTF-8''([^;]+)/i.exec(cd);
  if (star) {
    try {
      raw = decodeURIComponent(star[1]!.trim());
    } catch {
      return fallback;
    }
  } else {
    const m = /filename\s*=\s*(?:"([^"]*)"|([^;\s]+))/i.exec(cd);
    raw = m ? (m[1] ?? m[2] ?? null) : null;
  }
  if (raw === null) return fallback;
  let name = raw.split(/[\\/]/).pop() ?? "";
  // eslint-disable-next-line no-control-regex
  name = name.replace(/[\u0000-\u001f\u007f-\u009f]/g, "").replace(/^\.+/, "");
  return /\.natlas$/i.test(name) && name.length > ".natlas".length
    ? name
    : fallback;
}
