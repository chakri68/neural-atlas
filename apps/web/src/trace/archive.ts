import type {
  NatlasChecksums,
  NatlasEvents,
  NatlasManifest,
  NatlasModel,
  NatlasStats,
  NatlasTensorIndex,
  NatlasTokens,
} from "@neural-atlas/trace-schema/types";
import { NatlasError, invalid } from "./errors";
import { sha256 } from "./sha256";
import { decodeTensor, parseHeader, type HeaderResult } from "./safetensors";
import {
  REQUIRED,
  checkVersion,
  crossChecks,
  schemaProblems,
  type DocName,
  type Docs,
} from "./validate";
import { readCentralDirectory, readRange, type ZipEntry } from "./zip";

export interface LayerValues {
  positions: number;
  width: number;
  /** Row-major by position: `data[p * width + u]`. */
  data: Float32Array;
}

/** Largest single entry we will read into memory. */
const MAX_ENTRY_READ = 1024 ** 3;

async function parseJson(bytes: Uint8Array, name: string): Promise<unknown> {
  try {
    return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch {
    throw invalid(`${name}: not valid JSON`);
  }
}

/** Reads entries and verifies each one's SHA-256 once, on first read. */
class EntryReader {
  private readonly verdicts = new Map<string, Promise<void>>();
  checksums: Record<string, string> | undefined;

  constructor(
    private readonly blob: Blob,
    readonly entries: Map<string, ZipEntry>,
  ) {}

  async read(name: string): Promise<Uint8Array> {
    const e = this.entries.get(name);
    if (!e) throw invalid(`no such entry: ${name}`);
    if (e.size > MAX_ENTRY_READ)
      throw invalid(`${name}: entry is too large to read`);
    const bytes = await readRange(
      this.blob,
      e.dataOffset,
      e.dataOffset + e.size,
    );
    if (name !== "checksums.json") {
      let verdict = this.verdicts.get(name);
      if (!verdict) {
        const want =
          this.checksums && Object.hasOwn(this.checksums, name)
            ? this.checksums[name]
            : undefined;
        verdict = sha256(bytes).then((got) => {
          if (got !== want) throw new NatlasError("damaged", { entry: name });
        });
        this.verdicts.set(name, verdict);
      }
      await verdict;
    }
    return bytes;
  }
}

export class NatlasArchive {
  readonly manifest: NatlasManifest;
  readonly model: NatlasModel;
  readonly tokens: NatlasTokens;
  readonly events: NatlasEvents;
  readonly tensorIndex: NatlasTensorIndex;
  readonly stats: NatlasStats;
  readonly checksums: NatlasChecksums;

  private constructor(
    private readonly reader: EntryReader,
    docs: Docs,
  ) {
    this.manifest = docs["manifest.json"];
    this.model = docs["model.json"];
    this.tokens = docs["tokens.json"];
    this.events = docs["events.json"];
    this.tensorIndex = docs["tensors/index.json"];
    this.stats = docs["stats.json"];
    this.checksums = docs["checksums.json"];
  }

  /** Structural checks only: ZIP safety, schemas, version and cross-entry rules. */
  static async open(blob: Blob): Promise<NatlasArchive> {
    try {
      return await NatlasArchive.openInner(blob);
    } catch (e) {
      if (e instanceof NatlasError) throw e;
      const what = e instanceof Error ? `${e.name}: ${e.message}` : String(e);
      throw invalid(
        `unexpected failure while reading the file (${what.slice(0, 200)})`,
      );
    }
  }

  private static async openInner(blob: Blob): Promise<NatlasArchive> {
    const list = await readCentralDirectory(blob);
    const entries = new Map(list.map((e) => [e.name, e]));
    const missing = REQUIRED.filter((n) => !entries.has(n));
    if (missing.length)
      throw invalid(`missing required entries: ${missing.join(", ")}`);
    const reader = new EntryReader(blob, entries);

    // checksums.json is the root of trust and has no checksum of its own.
    const sums = await parseJson(
      await reader.read("checksums.json"),
      "checksums.json",
    );
    const sumProblems = schemaProblems("checksums.json", sums);
    if (sumProblems.length) throw invalid(...sumProblems);
    const checksums = sums as NatlasChecksums;
    reader.checksums = checksums.entries;
    const names = new Set(entries.keys());
    const problems: string[] = [];
    for (const n of [...names].sort()) {
      if (n !== "checksums.json" && !Object.hasOwn(checksums.entries, n)) {
        problems.push(`checksum: no checksum listed for ${JSON.stringify(n)}`);
      }
    }
    for (const n of Object.keys(checksums.entries).sort()) {
      if (!names.has(n)) {
        problems.push(
          `checksum: lists ${JSON.stringify(n)}, which is not in the archive`,
        );
      }
    }
    if (problems.length) throw invalid(...problems);

    const docs: Partial<Docs> = { "checksums.json": checksums };
    for (const name of REQUIRED) {
      if (name === "checksums.json") continue;
      const doc = await parseJson(await reader.read(name), name);
      if (name === "manifest.json") checkVersion(doc);
      (docs as Record<DocName, unknown>)[name] = doc;
    }
    const schema = REQUIRED.flatMap((n) => schemaProblems(n, docs[n]));
    if (schema.length) throw invalid(...schema);
    const all = docs as Docs;

    const headers = new Map<string, HeaderResult>();
    const chunkEntries = [
      ...new Set(all["tensors/index.json"].chunks.map((c) => c.entry)),
    ];
    for (let i = 0; i < chunkEntries.length; i += 32) {
      await Promise.all(
        chunkEntries.slice(i, i + 32).map(async (name) => {
          const e = entries.get(name);
          if (!e) return;
          headers.set(
            name,
            await parseHeader(
              (s, t) => readRange(blob, e.dataOffset + s, e.dataOffset + t),
              e.size,
            ),
          );
        }),
      );
    }
    const deep = crossChecks(all, names, headers);
    if (deep.length) throw invalid(...deep);

    return new NatlasArchive(reader, all);
  }

  /** Bytes of an entry, after verifying its SHA-256 on the first read. */
  readEntry(name: string): Promise<Uint8Array> {
    return this.reader.read(name);
  }

  /** All recorded positions of one layer, decoded to float32. */
  async readLayer(kind: string, layer: number): Promise<LayerValues> {
    const chunks = this.tensorIndex.chunks
      .filter((c) => c.kind === kind && c.layer === layer)
      .sort((a, b) => a.position_start - b.position_start);
    const first = chunks[0];
    if (!first) throw invalid(`no data for ${kind} layer ${layer}`);
    const width = first.shape[1];
    const positions = chunks.reduce((n, c) => n + c.shape[0], 0);
    const data = new Float32Array(positions * width);
    let at = 0;
    for (const c of chunks) {
      const part = decodeTensor(
        await this.readEntry(c.entry),
        c.tensor,
        c.dtype,
      );
      if (part.length !== c.shape[0] * c.shape[1])
        throw invalid(`${c.entry}: wrong tensor size`);
      data.set(part, at);
      at += part.length;
    }
    return { positions, width, data };
  }

  /** Verify every entry's SHA-256; rejects with `damaged` on the first mismatch. */
  async verifyAll(
    onProgress?: (done: number, total: number) => void,
  ): Promise<void> {
    const names = Object.keys(this.checksums.entries).sort();
    onProgress?.(0, names.length);
    let done = 0;
    for (const name of names) {
      await this.readEntry(name);
      onProgress?.(++done, names.length);
    }
  }
}
