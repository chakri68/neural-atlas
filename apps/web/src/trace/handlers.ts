/** Worker-side request handlers. All archive work happens here, never on the main thread. */
import {
  profiles,
  rankToDisc,
  samplePositions,
  topTwoComponents,
} from "../brain/layoutMath";
import { colourise, overviewRowScale, toUnit } from "../atlas/colour";
import { NatlasArchive, type LayerValues } from "./archive";
import { ByteLru } from "./cache";
import { invalid } from "./errors";
import { layoutGrid, poolTo } from "./pool";
import type {
  Activation,
  ActivationRequest,
  BrainLayout,
  BrainLayoutRequest,
  NeuronColours,
  NeuronColoursRequest,
  OverviewOptions,
  PartActivityRequest,
  TraceSummary,
  UnitHistory,
  UnitRef,
  UnitTile,
  UnitTileRequest,
  Tile,
} from "./protocol";
import { rankOf } from "./rank";
import { withTransfer, type Handler } from "./rpc";

/** Budget for decoded float32 chunks held by the worker (spec §13). */
export const LRU_BYTES = 256 * 1024 * 1024;

const DIM_ALPHA = 0.35;

/**
 * Order-independent 64-bit FNV-1a digest (hex) over `name:hash` pairs, such
 * as checksums.json's entries: any content change changes some hash.
 */
export function contentDigest(entries: Record<string, string>): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (const name of Object.keys(entries).sort()) {
    const line = `${name}:${entries[name]}\n`;
    for (let i = 0; i < line.length; i++) {
      const c = line.charCodeAt(i);
      h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
      h2 = Math.imul(h2 ^ c, 0x5bd1e995) >>> 0;
    }
  }
  return h1.toString(16).padStart(8, "0") + h2.toString(16).padStart(8, "0");
}

export function createHandlers(lruBytes = LRU_BYTES): Record<string, Handler> {
  let archive: NatlasArchive | undefined;
  let generation = 0;
  const lru = new ByteLru<string, LayerValues>(
    lruBytes,
    (v) => v.data.byteLength,
  );
  const inflight = new Map<string, Promise<LayerValues>>();

  const need = (): NatlasArchive => {
    if (!archive) throw new Error("no recording is open");
    return archive;
  };

  const hasLayer = (a: NatlasArchive, kind: string, layer: number) =>
    a.tensorIndex.chunks.some((c) => c.kind === kind && c.layer === layer);

  async function layerData(
    a: NatlasArchive,
    kind: string,
    layer: number,
  ): Promise<LayerValues> {
    const key = `${kind}\0${layer}`;
    const hit = lru.get(key);
    if (hit) return hit;
    let p = inflight.get(key);
    if (!p) {
      const gen = generation;
      p = a
        .readLayer(kind, layer)
        .then((v) => {
          if (gen === generation) lru.set(key, v);
          return v;
        })
        .finally(() => inflight.delete(key));
      inflight.set(key, p);
    }
    return p;
  }

  const isRecorded = (a: NatlasArchive, v: LayerValues, position: number) =>
    Number.isInteger(position) &&
    position >= 0 &&
    position < v.positions &&
    a.tokens[position]?.recorded === true;

  const layerStats = (a: NatlasArchive, kind: string, layer: number) => {
    const k = a.stats.kinds[kind];
    const l = k?.layers.find((x) => x.layer === layer);
    if (!k || !l) throw invalid(`no statistics for ${kind} layer ${layer}`);
    return { k, l };
  };

  const tileResult = <T extends Tile>(t: T): T =>
    withTransfer(t, [t.rgba.buffer]);

  return {
    async open({ source }: { source: Blob; name: string }) {
      archive = undefined;
      const gen = ++generation;
      lru.clear();
      inflight.clear();
      const a = await NatlasArchive.open(source);
      if (gen !== generation)
        throw new DOMException("Superseded by a newer open", "AbortError");
      archive = a;
      const summary: TraceSummary = {
        manifest: a.manifest,
        model: a.model,
        tokens: a.tokens,
        events: a.events,
        stats: a.stats,
        coverage: {
          kinds: [...new Set(a.tensorIndex.chunks.map((c) => c.kind))],
          recordedPositions: a.tokens.filter((t) => t.recorded).length,
          metrics: ["abs", "signed"],
        },
        digest: contentDigest(a.checksums.entries),
      };
      return summary;
    },

    async getUnitTile(req: UnitTileRequest, ctx) {
      const a = need();
      const { kind, layer, position, level } = req;
      if (!Number.isInteger(level) || level < 0 || level > 7)
        throw invalid(`bad level ${level}`);
      const { l } = layerStats(a, kind, layer);
      const pct =
        req.scaleMode === "shared"
          ? (a.stats.kinds[kind]!.shared_content_percentiles ??
            l.percentiles_content ??
            l.percentiles_all)
          : (l.percentiles_content ?? l.percentiles_all);
      const data = hasLayer(a, kind, layer)
        ? await layerData(a, kind, layer)
        : undefined;
      ctx.signal.throwIfAborted();
      const width = data?.width ?? a.manifest.model.intermediate_size;
      const recorded = data !== undefined && isRecorded(a, data, position);
      const row = recorded
        ? data.data.subarray(position * data.width, (position + 1) * data.width)
        : new Float32Array(width);
      const g = poolTo(layoutGrid(row), level);
      const rgba = new Uint8ClampedArray(g.values.length * 4);
      if (recorded) {
        colourise(g.values, rgba, {
          transform: req.transform,
          palette: req.palette,
          pct,
          empty: g.empty,
          ...(req.dim !== undefined && { dim: req.dim }),
        });
      }
      const out: UnitTile = { width: g.cols, height: g.rows, rgba, recorded };
      return tileResult(out);
    },

    getOverviewTile(opts: OverviewOptions) {
      const a = need();
      const k = a.stats.kinds[opts.kind];
      if (!k) throw invalid(`no statistics for ${opts.kind}`);
      const layers = [...k.layers].sort((x, y) => x.layer - y.layer);
      const width = a.tokens.length;
      const rgba = new Uint8ClampedArray(width * layers.length * 4);
      const contentMask = a.tokens.map(
        (t) => t.recorded && t.role !== "special" && t.role !== "template",
      );
      layers.forEach((l, row) => {
        const rms = a.tokens.map((t, p) =>
          t.recorded && p < l.token_rms.length
            ? (l.token_rms[p] ?? null)
            : null,
        );
        const { c, top } = overviewRowScale(rms, contentMask);
        const values = Float32Array.from(rms, (v) => v ?? NaN);
        const empty = Uint8Array.from(a.tokens, (t, p) =>
          t.recorded && p < l.token_rms.length ? 0 : 1,
        );
        const out = rgba.subarray(row * width * 4, (row + 1) * width * 4);
        colourise(values, out, {
          transform: "symlog",
          palette: "sequential",
          pct: [0, 0, 0, c, 0, 0, 0, top, top],
          empty,
        });
        if (opts.dim) {
          for (let p = 0; p < width; p++) {
            if (!contentMask[p] && !empty[p])
              out[p * 4 + 3] = Math.round(out[p * 4 + 3]! * DIM_ALPHA);
          }
        }
      });
      const tile: Tile = { width, height: layers.length, rgba };
      return tileResult(tile);
    },

    async getActivation(req: ActivationRequest, ctx): Promise<Activation> {
      const a = need();
      if (!hasLayer(a, req.kind, req.layer)) return { notRecorded: true };
      const data = await layerData(a, req.kind, req.layer);
      ctx.signal.throwIfAborted();
      if (!isRecorded(a, data, req.position)) return { notRecorded: true };
      if (!Number.isInteger(req.unit) || req.unit < 0 || req.unit >= data.width)
        throw invalid(`unit ${req.unit} out of range`);
      const row = data.data.subarray(
        req.position * data.width,
        (req.position + 1) * data.width,
      );
      return { value: row[req.unit]!, ...rankOf(row, req.unit) };
    },

    async getUnitHistory(req: UnitRef, ctx) {
      const a = need();
      const n = a.tokens.length;
      const values = new Float32Array(n);
      const recorded = new Uint8Array(n);
      if (hasLayer(a, req.kind, req.layer)) {
        const data = await layerData(a, req.kind, req.layer);
        ctx.signal.throwIfAborted();
        if (
          !Number.isInteger(req.unit) ||
          req.unit < 0 ||
          req.unit >= data.width
        )
          throw invalid(`unit ${req.unit} out of range`);
        for (let p = 0; p < n; p++) {
          if (isRecorded(a, data, p)) {
            values[p] = data.data[p * data.width + req.unit]!;
            recorded[p] = 1;
          }
        }
      }
      return withTransfer({ values, recorded }, [
        values.buffer,
        recorded.buffer,
      ]);
    },

    async getBrainLayout(req: BrainLayoutRequest, ctx) {
      const a = need();
      const { kind, layer } = req;
      const l = a.stats.kinds[kind]?.layers.find((x) => x.layer === layer);
      if (!l || !hasLayer(a, kind, layer)) {
        const out: BrainLayout = {
          layer,
          width: a.manifest.model.intermediate_size,
          xy: null,
          reason: "not-recorded",
        };
        return out;
      }
      ctx.signal.throwIfAborted();
      const data = await layerData(a, kind, layer);
      ctx.signal.throwIfAborted();
      const content: number[] = [];
      for (let p = 0; p < a.tokens.length; p++) {
        const t = a.tokens[p]!;
        if (
          t.recorded &&
          t.role !== "special" &&
          t.role !== "template" &&
          isRecorded(a, data, p)
        )
          content.push(p);
      }
      if (content.length < 2) {
        const out: BrainLayout = {
          layer,
          width: data.width,
          xy: null,
          reason: "too-few-tokens",
        };
        return out;
      }
      const positions = samplePositions(content, 64);
      const p50 = (l.percentiles_content ?? l.percentiles_all)[3]!;
      const prof = profiles(data.data, data.width, positions, p50);
      ctx.signal.throwIfAborted();
      const scores = topTwoComponents(prof, data.width, positions.length);
      ctx.signal.throwIfAborted();
      const inter = new Float32Array(2 * data.width);
      for (let n = 0; n < data.width; n++) {
        inter[2 * n] = scores[n]!;
        inter[2 * n + 1] = scores[data.width + n]!;
      }
      const xy = rankToDisc(inter);
      const out: BrainLayout = { layer, width: data.width, xy };
      return withTransfer(out, [xy.buffer]);
    },

    async getNeuronColours(req: NeuronColoursRequest, ctx) {
      const a = need();
      const { kind, position } = req;
      const k = a.stats.kinds[kind];
      if (!k) throw invalid(`no statistics for ${kind}`);
      const dim =
        req.dimTemplates && a.tokens[position]?.role === "template"
          ? DIM_ALPHA
          : undefined;
      const layers: NeuronColours["layers"] = [];
      const buffers: ArrayBuffer[] = [];
      for (const l of [...k.layers].sort((x, y) => x.layer - y.layer)) {
        const pct =
          req.scaleMode === "shared"
            ? (k.shared_content_percentiles ??
              l.percentiles_content ??
              l.percentiles_all)
            : (l.percentiles_content ?? l.percentiles_all);
        ctx.signal.throwIfAborted();
        const data = hasLayer(a, kind, l.layer)
          ? await layerData(a, kind, l.layer)
          : undefined;
        ctx.signal.throwIfAborted();
        const width = data?.width ?? a.manifest.model.intermediate_size;
        const recorded = data !== undefined && isRecorded(a, data, position);
        const rgba = new Uint8ClampedArray(width * 4);
        if (recorded) {
          colourise(
            data.data.subarray(position * width, (position + 1) * width),
            rgba,
            {
              transform: req.transform,
              palette: req.palette,
              pct,
              ...(dim !== undefined && { dim }),
            },
          );
        }
        buffers.push(rgba.buffer);
        layers.push({ recorded, width, rgba });
      }
      const out: NeuronColours = { position, layers };
      return withTransfer(out, buffers);
    },

    async getPartActivity(req: PartActivityRequest, ctx) {
      const a = need();
      const { kind, position, parts, partOf } = req;
      const k = a.stats.kinds[kind];
      if (!k) throw invalid(`no statistics for ${kind}`);
      if (!Number.isInteger(parts) || parts < 1 || parts > 256)
        throw invalid("invalid part count");
      const sums = new Float64Array(parts);
      const counts = new Float64Array(parts);
      let offset = 0;
      for (const l of [...k.layers].sort((x, y) => x.layer - y.layer)) {
        ctx.signal.throwIfAborted();
        const data = hasLayer(a, kind, l.layer)
          ? await layerData(a, kind, l.layer)
          : undefined;
        ctx.signal.throwIfAborted();
        const width = data?.width ?? a.manifest.model.intermediate_size;
        if (offset + width > partOf.length)
          throw invalid("partOf does not cover every neuron");
        if (data !== undefined && isRecorded(a, data, position)) {
          const pct = l.percentiles_content ?? l.percentiles_all;
          const row = data.data.subarray(
            position * width,
            (position + 1) * width,
          );
          for (let i = 0; i < width; i++) {
            const part = partOf[offset + i]!;
            const x = row[i]!;
            if (part >= parts || !Number.isFinite(x)) continue;
            sums[part]! += toUnit(Math.abs(x), req.transform, pct);
            counts[part]!++;
          }
        }
        offset += width;
      }
      if (offset !== partOf.length)
        throw invalid("partOf does not cover every neuron");
      const out = new Float32Array(parts);
      for (let i = 0; i < parts; i++)
        out[i] = counts[i]! > 0 ? sums[i]! / counts[i]! : NaN;
      return withTransfer(out, [out.buffer]);
    },

    async verifyAll(_: unknown, ctx) {
      await need().verifyAll((done, total) => ctx.progress([done, total]));
    },
  };
}
