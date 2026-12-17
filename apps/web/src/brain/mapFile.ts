/**
 * Reading and matching `natlas-map` files. A map is untrusted input (a local file, or a lab or
 * release file that may have been edited), so every size is checked against the text that was
 * actually supplied before anything the size of the point count is allocated.
 */
import type { NatlasMap } from "@neural-atlas/trace-schema/types";
import { validateNatlasMap } from "@neural-atlas/trace-schema/validators";
import type { TraceSummary } from "../trace/provider";

export type {
  NatlasMap,
  NatlasMapPart,
} from "@neural-atlas/trace-schema/types";

export const MAP_MISMATCH_STATUS =
  "This map was made for a different model; showing blocks.";

/** A map for Gemma 3 1B is about 2 MB; this leaves room for much larger models. */
export const MAX_MAP_BYTES = 64 * 1024 * 1024;

/** The decoded neuron arrays, in point order (layer, then index). */
export interface MapNeurons {
  /** Part id per neuron. */
  part: Uint8Array;
  /** Interleaved (u, v) per neuron, each in [-1, 1]. */
  uv: Float32Array;
  /** Confidence per neuron, in [0, 1]. */
  confidence: Float32Array;
}

const decoded = new WeakMap<NatlasMap, MapNeurons>();

/** The neuron arrays of a map that `parseMap` accepted. */
export function decodedNeurons(map: NatlasMap): MapNeurons {
  const n = decoded.get(map);
  if (!n) throw new Error("this map was not read by parseMap");
  return n;
}

const base64Length = (bytes: number): number => 4 * Math.ceil(bytes / 3);

function fromBase64(s: string, bytes: number): Uint8Array {
  if (s.length !== base64Length(bytes))
    throw new Error("a neuron array has the wrong length");
  let bin: string;
  try {
    bin = atob(s);
  } catch {
    throw new Error("a neuron array is not valid base64");
  }
  if (bin.length !== bytes)
    throw new Error("a neuron array has the wrong length");
  const out = new Uint8Array(bytes);
  for (let i = 0; i < bytes; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/** Number of points (neurons) a width list describes; null widths contribute nothing. */
function pointCount(widths: readonly (number | null)[]): number {
  let n = 0;
  for (const w of widths) {
    if (w === null) continue;
    if (!Number.isSafeInteger(w) || w < 0)
      throw new Error("a width is invalid");
    n += w;
  }
  return n;
}

function check(map: NatlasMap): MapNeurons {
  const n = pointCount(map.model.widths);
  // The arrays are base64 text of known size: refuse a count they cannot hold before decoding.
  if (
    base64Length(n) !== map.neurons.part.length ||
    base64Length(2 * n * 2) !== map.neurons.uv.length ||
    base64Length(n) !== map.neurons.confidence.length
  )
    throw new Error("the neuron arrays do not match the widths");
  if (map.parts.length !== map.settings.k + 1)
    throw new Error("the number of parts does not match settings.k");
  map.parts.forEach((p, i) => {
    if (p.id !== i) throw new Error("parts are not numbered in order");
  });
  const part = fromBase64(map.neurons.part, n);
  // One pass: per-part, per-layer counts, to check each part's size and blocks histogram.
  const layers = map.model.widths.length;
  const counts = new Uint32Array(map.parts.length * layers);
  let i = 0;
  for (let l = 0; l < layers; l++) {
    const w = map.model.widths[l] ?? 0;
    for (const end = i + w; i < end; i++) {
      const p = part[i]!;
      if (p >= map.parts.length)
        throw new Error("a neuron names a part that does not exist");
      counts[p * layers + l]!++;
    }
  }
  map.parts.forEach((p, id) => {
    let size = 0;
    if (p.blocks.length !== layers)
      throw new Error(`part ${id}: size or blocks do not match its neurons`);
    for (let l = 0; l < layers; l++) {
      const c = counts[id * layers + l]!;
      if (p.blocks[l] !== c)
        throw new Error(`part ${id}: size or blocks do not match its neurons`);
      size += c;
    }
    if (p.size !== size)
      throw new Error(`part ${id}: size or blocks do not match its neurons`);
  });
  const rawUv = fromBase64(map.neurons.uv, n * 4);
  const view = new DataView(rawUv.buffer, rawUv.byteOffset, rawUv.byteLength);
  const uv = new Float32Array(n * 2);
  for (let i = 0; i < uv.length; i++) {
    const v = view.getInt16(i * 2, true);
    // -32768 is outside [-1, 1] once divided by 32767.
    if (v === -32768) throw new Error("a uv coordinate is out of range");
    uv[i] = v / 32767;
  }
  const rawConf = fromBase64(map.neurons.confidence, n);
  const confidence = new Float32Array(n);
  for (let i = 0; i < n; i++) confidence[i] = rawConf[i]! / 255;
  return { part, uv, confidence };
}

/** Validates map bytes against the schema and the decoded sizes. Returns the map or an Error. */
export function parseMap(bytes: Uint8Array): NatlasMap | Error {
  try {
    if (bytes.byteLength > MAX_MAP_BYTES)
      throw new Error("the map file is too large");
    let doc: unknown;
    try {
      doc = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
    } catch {
      throw new Error("the file is not valid JSON");
    }
    if (!validateNatlasMap(doc)) {
      const e = validateNatlasMap.errors?.[0];
      throw new Error(
        `not a natlas-map file${e ? ` (${e.instancePath || "/"} ${e.message ?? "is invalid"})` : ""}`,
      );
    }
    const map = doc as NatlasMap;
    decoded.set(map, check(map));
    return map;
  } catch (e) {
    return e instanceof Error ? e : new Error(String(e));
  }
}

/** The width of each layer's neurons of `kind` in a recording; null where it has none. */
export function recordingWidths(
  summary: TraceSummary,
  kind: string,
): (number | null)[] {
  const out: (number | null)[] = new Array(
    summary.manifest.model.num_layers,
  ).fill(null);
  for (const c of summary.model.components)
    if (c.kind === kind && c.layer >= 0 && c.layer < out.length)
      out[c.layer] = c.width;
  return out;
}

/** The neuron kind a map is drawn for: the MLP intermediate when recorded, else the first kind. */
export function mapKind(summary: TraceSummary): string {
  return summary.coverage.kinds.includes("mlp.intermediate")
    ? "mlp.intermediate"
    : (summary.coverage.kinds[0] ?? "mlp.intermediate");
}

export type MapMatch = { ok: true } | { ok: false; reason: string };

/** A map applies only when model id, revision and every layer width are the same. */
export function matchMap(
  map: NatlasMap,
  summary: TraceSummary,
  kind: string,
): MapMatch {
  const m = summary.manifest.model;
  if (map.model.id !== m.checkpoint)
    return { ok: false, reason: "different model" };
  if ((map.model.revision ?? null) !== (m.revision ?? null))
    return { ok: false, reason: "different revision" };
  const want = recordingWidths(summary, kind);
  const have = map.model.widths;
  if (want.length !== have.length || want.some((w, i) => w !== have[i]))
    return { ok: false, reason: "different widths" };
  return { ok: true };
}
