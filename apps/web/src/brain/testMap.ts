/** Test helper: builds a valid natlas-map for given widths and per-neuron functions, read by parseMap. */
import { parseMap, type NatlasMap, type NatlasMapPart } from "./mapFile";

export interface TestMapOpts {
  id?: string;
  revision?: string | null;
  widths: number[];
  /** Number of parts before Quiet (settings.k); Quiet is part k. */
  k: number;
  partOf(i: number): number;
  uv?(i: number): [number, number];
  confidence?(i: number): number;
  /** Overrides per part id (names, lifts, tokens, prompts). */
  parts?: Partial<Record<number, Partial<NatlasMapPart>>>;
  probeCount?: number;
}

const b64 = (bytes: Uint8Array): string => {
  let s = "";
  for (const b of bytes) s += String.fromCharCode(b);
  return btoa(s);
};

/** The map document (not yet parsed). */
export function testMapDoc(o: TestMapOpts): Record<string, unknown> {
  const n = o.widths.reduce((a, b) => a + b, 0);
  const part = new Uint8Array(n);
  const uvBytes = new Uint8Array(n * 4);
  const uvView = new DataView(uvBytes.buffer);
  const conf = new Uint8Array(n);
  const sizes = new Array<number>(o.k + 1).fill(0);
  const blocks = Array.from({ length: o.k + 1 }, () =>
    new Array<number>(o.widths.length).fill(0),
  );
  let i = 0;
  o.widths.forEach((w, l) => {
    for (let j = 0; j < w; j++, i++) {
      const p = o.partOf(i);
      part[i] = p;
      sizes[p]!++;
      blocks[p]![l]!++;
      const [u, v] = o.uv?.(i) ?? [0, 0];
      uvView.setInt16(i * 4, Math.round(u * 32767), true);
      uvView.setInt16(i * 4 + 2, Math.round(v * 32767), true);
      conf[i] = Math.round((o.confidence?.(i) ?? 0.5) * 255);
    }
  });
  const parts = sizes.map((size, id): NatlasMapPart => ({
    id,
    auto_name: id === o.k ? "Quiet" : `part ${id}`,
    name: null,
    reviewed: false,
    size,
    blocks: blocks[id]!,
    tag_lift: {},
    top_prompts: [],
    top_tokens: [],
    ...o.parts?.[id],
  }));
  return {
    format: "natlas-map",
    version: 1,
    model: {
      id: o.id ?? "tiny",
      revision: o.revision ?? null,
      kind: "mlp",
      widths: o.widths,
    },
    probe_set: {
      id: "probe",
      sha256: "0".repeat(64),
      count: o.probeCount ?? 30,
    },
    settings: { k: o.k, seed: 0, ari: 0.7, topk: 3 },
    parts,
    neurons: { part: b64(part), uv: b64(uvBytes), confidence: b64(conf) },
  };
}

/** A parsed map (decoded neurons available). Throws if parseMap refuses it. */
export function testMap(o: TestMapOpts): NatlasMap {
  const r = parseMap(new TextEncoder().encode(JSON.stringify(testMapDoc(o))));
  if (r instanceof Error) throw r;
  return r;
}
