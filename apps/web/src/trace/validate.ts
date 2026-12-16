import type {
  NatlasChecksums,
  NatlasEvents,
  NatlasManifest,
  NatlasModel,
  NatlasStats,
  NatlasTensorIndex,
  NatlasTokens,
} from "@neural-atlas/trace-schema/types";
import {
  validateChecksums,
  validateEvents,
  validateManifest,
  validateModel,
  validateStats,
  validateTensorIndex,
  validateTokens,
} from "@neural-atlas/trace-schema/validators";
import { MAX_DETAILS, NatlasError } from "./errors";
import { DTYPES, type HeaderResult, type TensorDesc } from "./safetensors";

export const REQUIRED = [
  "manifest.json",
  "model.json",
  "tokens.json",
  "events.json",
  "tensors/index.json",
  "stats.json",
  "checksums.json",
] as const;

export interface Docs {
  "manifest.json": NatlasManifest;
  "model.json": NatlasModel;
  "tokens.json": NatlasTokens;
  "events.json": NatlasEvents;
  "tensors/index.json": NatlasTensorIndex;
  "stats.json": NatlasStats;
  "checksums.json": NatlasChecksums;
}
export type DocName = keyof Docs;

const PCT_LEVELS = [1, 5, 25, 50, 75, 95, 99, 99.9, 100];

// Precompiled at build time (Ajv standalone code): no runtime code generation, so the viewer's CSP
// needs no unsafe-eval. First failure only, which keeps hostile documents cheap.
const validators = {
  "manifest.json": validateManifest,
  "model.json": validateModel,
  "tokens.json": validateTokens,
  "events.json": validateEvents,
  "tensors/index.json": validateTensorIndex,
  "stats.json": validateStats,
  "checksums.json": validateChecksums,
} as const;

/** First schema violation of `doc` against the schema for `name`, or `[]`. */
export function schemaProblems(name: DocName, doc: unknown): string[] {
  const validate = validators[name];
  if (validate(doc)) return [];
  const e = validate.errors?.[0];
  const where = e?.instancePath || "<root>";
  return [
    `schema: ${name} at ${where}: ${(e?.message ?? "invalid").slice(0, 200)}`,
  ];
}

/** Throws `version` when the manifest declares a newer major version, `invalid` for a bad format. */
export function checkVersion(manifest: unknown): void {
  if (typeof manifest !== "object" || manifest === null) return;
  const m = manifest as Record<string, unknown>;
  if (m.format !== "natlas") {
    throw new NatlasError("invalid", {
      details: [`manifest.json: unknown format ${JSON.stringify(m.format)}`],
    });
  }
  const v = m.schema_version;
  const major = typeof v === "string" ? v.split(".")[0] : undefined;
  if (major === undefined || !/^[0-9]+$/.test(major)) {
    throw new NatlasError("invalid", {
      details: [`schema_version ${JSON.stringify(v)} is unsupported`],
    });
  }
  if (major !== "1") {
    throw new NatlasError(Number(major) > 1 ? "version" : "invalid", {
      formatVersion: major,
      details: [
        `schema_version ${JSON.stringify(v)} is unsupported (major must be 1)`,
      ],
    });
  }
}

type Chunk = NatlasTensorIndex["chunks"][number];

function checkChunk(c: Chunk, head: HeaderResult | undefined): string[] {
  const entry = c.entry;
  if (!head)
    return [
      `tensors/index.json lists ${JSON.stringify(entry)}, which is not in the archive`,
    ];
  if (!head.ok) return [`${entry}: ${head.problem}`];
  const desc = head.header[c.tensor];
  if (typeof desc !== "object" || desc === null || Array.isArray(desc)) {
    return [`${entry}: header has no tensor ${JSON.stringify(c.tensor)}`];
  }
  const d = desc as TensorDesc;
  const out: string[] = [];
  const shape = d.shape;
  if (JSON.stringify(shape) !== JSON.stringify(c.shape)) {
    out.push(
      `${entry}: header shape ${JSON.stringify(shape)} disagrees with index shape [${c.shape}]`,
    );
  }
  if (c.shape[0] !== c.position_end - c.position_start) {
    out.push(
      `${entry}: index shape [${c.shape}] disagrees with its position range`,
    );
  }
  const dt = DTYPES[c.dtype];
  if (!dt || d.dtype !== dt.name) {
    out.push(
      `${entry}: header dtype ${JSON.stringify(d.dtype)} disagrees with ${c.dtype}`,
    );
  }
  const offsets = d.data_offsets;
  const ok =
    Array.isArray(offsets) &&
    offsets.length === 2 &&
    offsets.every((o) => Number.isInteger(o)) &&
    (offsets[0] as number) >= 0 &&
    (offsets[0] as number) <= (offsets[1] as number) &&
    (offsets[1] as number) <= head.dataLen;
  if (!ok) {
    out.push(
      `${entry}: data offsets ${JSON.stringify(offsets)} are out of bounds (data is ${head.dataLen} bytes)`,
    );
  } else if (
    Array.isArray(shape) &&
    dt &&
    shape.every((s) => Number.isInteger(s) && s >= 0) &&
    (offsets[1] as number) - (offsets[0] as number) !==
      (shape as number[]).reduce((a, b) => a * b, 1) * dt.bytes
  ) {
    out.push(`${entry}: data size does not match shape [${shape}] and dtype`);
  }
  return out;
}

/** Bounds the work and DOM/GPU size a hostile manifest can request from the viewer. */
export const MAX_TOKENS = 65_536;
export const MAX_LAYERS = 4096;
export const TOO_LONG = `This recording is too long for this viewer (more than ${MAX_TOKENS.toLocaleString("en-US")} tokens).`;

function checkNumLayers(docs: Docs): string[] {
  const n = docs["manifest.json"].model.num_layers;
  let top = -1;
  for (const c of docs["model.json"].components)
    if (c.layer > top) top = c.layer;
  if (n === top + 1 && n <= MAX_LAYERS) return [];
  return [
    `manifest.json: model.num_layers ${n} must equal the highest component layer + 1 (${top + 1}) and be at most ${MAX_LAYERS}`,
  ];
}

function checkTokens(tokens: NatlasTokens): {
  problems: string[];
  recorded: number;
} {
  const out: string[] = [];
  if (tokens.some((t, i) => t.position !== i)) {
    out.push("tokens: positions are not 0..N-1 in order");
  }
  const unrecorded: number[] = [];
  tokens.forEach((t, i) => {
    if (!t.recorded) unrecorded.push(i);
  });
  const want = tokens.length ? [tokens.length - 1] : [];
  if (
    unrecorded.length !== want.length ||
    unrecorded.some((u, i) => u !== want[i])
  ) {
    out.push(
      `tokens: expected exactly one unrecorded token, the last; got [${unrecorded.slice(0, 5)}]`,
    );
  }
  return { problems: out, recorded: tokens.length - unrecorded.length };
}

function checkCoverage(
  chunks: Chunk[],
  docs: Docs,
  recorded: number,
): string[] {
  const out: string[] = [];
  const groups = new Map<string, Chunk[]>();
  for (const c of chunks) {
    const key = `${c.kind}\u0000${c.layer}`;
    const g = groups.get(key);
    if (g) g.push(c);
    else groups.set(key, [c]);
  }
  for (const comp of docs["model.json"].components) {
    if (!groups.has(`${comp.kind}\u0000${comp.layer}`)) {
      out.push(`coverage: no chunks for ${comp.kind} layer ${comp.layer}`);
    }
  }
  for (const parts of groups.values()) {
    const { kind, layer } = parts[0]!;
    let next = 0;
    let broke = false;
    for (const c of [...parts].sort(
      (a, b) => a.position_start - b.position_start,
    )) {
      if (c.position_start !== next) {
        out.push(
          `coverage: ${kind} layer ${layer} has a gap or overlap at ${next}`,
        );
        broke = true;
        break;
      }
      next = c.position_end;
    }
    if (!broke && next !== recorded) {
      out.push(
        `coverage: ${kind} layer ${layer} ends at ${next}, expected ${recorded}`,
      );
    }
  }
  return out;
}

const ENTRY_RE =
  /^tensors\/([a-z0-9_]+)\/layer_(\d{3,})\/chunk_(\d{3,})\.safetensors$/;

function checkIndex(chunks: Chunk[], docs: Docs): string[] {
  const out: string[] = [];
  const widths = new Map<string, number>();
  for (const c of docs["model.json"].components)
    widths.set(`${c.kind}\u0000${c.layer}`, c.width);
  const storage = docs["manifest.json"].capture.storage_dtype;
  const seen = new Set<string>();
  for (const c of chunks) {
    const entry = c.entry;
    if (seen.has(entry)) {
      out.push(
        `tensors/index.json: ${JSON.stringify(entry)} is referenced more than once`,
      );
    }
    seen.add(entry);
    const m = ENTRY_RE.exec(entry);
    if (!m || m[1] !== c.kind.split(".")[0] || Number(m[2]) !== c.layer) {
      out.push(
        `tensors/index.json: entry ${JSON.stringify(entry)} does not match kind ${JSON.stringify(c.kind)} layer ${c.layer}`,
      );
    }
    const width = widths.get(`${c.kind}\u0000${c.layer}`);
    if (width === undefined) {
      out.push(
        `${entry}: model.json has no component ${c.kind} layer ${c.layer}`,
      );
    } else if (c.shape[1] !== width) {
      out.push(
        `${entry}: width ${c.shape[1]} disagrees with model.json width ${width}`,
      );
    }
    if (c.dtype !== storage) {
      out.push(
        `${entry}: dtype ${c.dtype} disagrees with storage_dtype ${storage}`,
      );
    }
  }
  return out;
}

function checkStats(docs: Docs, recorded: number): string[] {
  const out: string[] = [];
  const stats = docs["stats.json"];
  if (JSON.stringify(stats.pct_levels) !== JSON.stringify(PCT_LEVELS)) {
    out.push(`stats: pct_levels [${stats.pct_levels}] is not [${PCT_LEVELS}]`);
  }
  const widths = new Map<string, Map<number, number>>();
  for (const comp of docs["model.json"].components) {
    const m = widths.get(comp.kind) ?? new Map<number, number>();
    m.set(comp.layer, comp.width);
    widths.set(comp.kind, m);
  }
  const kinds = Object.keys(stats.kinds).sort();
  const modelKinds = [...widths.keys()].sort();
  if (JSON.stringify(kinds) !== JSON.stringify(modelKinds)) {
    out.push(`stats: kinds [${kinds}] do not match model.json [${modelKinds}]`);
  }
  for (const [kind, body] of Object.entries(stats.kinds)) {
    const expected = [...(widths.get(kind)?.keys() ?? [])].sort(
      (a, b) => a - b,
    );
    const layers = body.layers.map((l) => l.layer).sort((a, b) => a - b);
    if (JSON.stringify(layers) !== JSON.stringify(expected)) {
      out.push(
        `stats: ${kind} needs exactly one entry per model layer [${expected.slice(0, 8)}]`,
      );
    }
    const badPos = body.excluded_positions.find(
      (p) => !(p >= 0 && p < recorded),
    );
    if (badPos !== undefined) {
      out.push(
        `stats: ${kind} excluded_positions has ${badPos}, outside 0..${recorded - 1}`,
      );
    }
    for (const lay of body.layers) {
      const where = `stats: ${kind} layer ${lay.layer}`;
      if (lay.token_rms.length !== recorded) {
        out.push(
          `${where}: token_rms has ${lay.token_rms.length} values, not ${recorded}`,
        );
      }
      const { position: pos, unit } = lay.max;
      if (pos !== null && !(pos >= 0 && pos < recorded)) {
        out.push(`${where}: max.position ${pos} is outside 0..${recorded - 1}`);
      }
      const width = widths.get(kind)?.get(lay.layer) ?? 0;
      if (unit !== null && !(unit >= 0 && unit < width)) {
        out.push(`${where}: max.unit ${unit} is outside 0..${width - 1}`);
      }
      if (out.length >= MAX_DETAILS) return out;
    }
  }
  return out;
}

function checkEvents(events: NatlasEvents, tokens: NatlasTokens): string[] {
  const out: string[] = [];
  const n = tokens.length;
  for (const e of events) {
    const where = `events: event ${e.event_id}`;
    if (e.query_positions.some((q) => !(q >= 0 && q < n))) {
      out.push(`${where}: query_positions fall outside 0..${n - 1}`);
    }
    const pred = e.predicted_position;
    if (!(pred < n)) {
      out.push(`${where}: predicted_position ${pred} is outside 0..${n - 1}`);
    } else if (e.emitted_token_id !== tokens[pred]!.token_id) {
      out.push(
        `${where}: emitted_token_id disagrees with tokens.json at ${pred}`,
      );
    }
    if (out.length >= MAX_DETAILS) break;
  }
  return out;
}

function checkExtra(names: Set<string>, docs: Docs): string[] {
  const allowed = new Set<string>([
    "manifest.json",
    ...Object.values(docs["manifest.json"].files),
  ]);
  for (const c of docs["tensors/index.json"].chunks) allowed.add(c.entry);
  return [...names]
    .filter((n) => !allowed.has(n))
    .sort()
    .slice(0, MAX_DETAILS)
    .map(
      (n) =>
        `unexpected entry ${JSON.stringify(n)} (not in the manifest or tensor index)`,
    );
}

/**
 * Cross-entry checks (port of the M3 validator's `_deep`). `headers` maps each distinct chunk entry
 * to its bounded safetensors header parse; a missing key means the entry is not in the archive.
 */
export function crossChecks(
  docs: Docs,
  names: Set<string>,
  headers: Map<string, HeaderResult>,
): string[] {
  if (docs["tokens.json"].length > MAX_TOKENS) return [TOO_LONG];
  const chunks = docs["tensors/index.json"].chunks;
  const out = checkExtra(names, docs);
  out.push(...checkNumLayers(docs));
  out.push(...checkIndex(chunks, docs));
  const checked = new Set<string>();
  for (const c of chunks) {
    if (checked.has(c.entry)) continue; // an aliased entry is reported by checkIndex
    checked.add(c.entry);
    out.push(...checkChunk(c, headers.get(c.entry)));
  }
  const { problems, recorded } = checkTokens(docs["tokens.json"]);
  out.push(...problems);
  out.push(...checkCoverage(chunks, docs, recorded));
  out.push(...checkStats(docs, recorded));
  out.push(...checkEvents(docs["events.json"], docs["tokens.json"]));
  return out;
}
