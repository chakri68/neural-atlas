/**
 * Brain controller: feeds a BrainRendererLike from a TraceProvider.
 *
 * - Layout: one getBrainLayout per layer, block 0 first, cached per
 *   (trace_id, kind) for the session. A kind change aborts the run; going
 *   back resumes from the first layer that has not landed.
 * - Colours: one getNeuronColours per (kind, position, colour settings),
 *   with an 8-entry LRU cache and a prefetch of position+1. Only the latest
 *   request is ever applied; superseded requests are aborted.
 * - Point order: layer by layer, then neuron index (see geometry.ts).
 * - Map (M9): when a neuron map applies to the kind (same widths), points
 *   are laid out by part (partsLayout) from the map's uv, groups are parts,
 *   and no layout is requested. Without one, blocks as above.
 */

import { componentWidths } from "../atlas/layout";
import type { Palette, Transform } from "../atlas/colour";
import type {
  NeuronColours,
  TraceProvider,
  TraceSummary,
} from "../trace/provider";
import { buildPositions } from "./geometry";
import type { NatlasMap } from "./mapFile";
import { partsLayout, type PartsLayout } from "./partsLayout";
import type { BrainRendererLike } from "./renderer";

export const EASE_MS = 180;
export const COLOUR_CACHE_SIZE = 8;
/** Upper bound on points, whatever the GPU allows. */
export const MAX_BRAIN_POINTS = 4_000_000;
/** Longest a layout request waits for the first colours of a kind. */
export const COLOUR_GATE_MS = 300;

export interface ColourParams {
  position: number;
  transform: Transform;
  palette: Palette;
  scaleMode: "layer" | "shared";
  dimTemplates: boolean;
}

export interface BrainControllerOpts {
  now(): number;
  reducedMotion(): boolean;
  /** The renderer's point limit (texture width × max texture height). */
  maxPoints?: number;
  /** Called when positions, colours or progress change (the view should redraw). */
  onChange?(): void;
}

export interface LayoutProgress {
  done: number;
  total: number;
  /** Layers kept on their placeholder because too few tokens were recorded. */
  tooFew: number[];
}

type LayerStatus = "ok" | "too-few-tokens" | "not-recorded" | "failed";

interface LayoutEntry {
  xy: (Float32Array | null)[];
  status: (LayerStatus | undefined)[];
  /** now() when the first request went out, and when the last layer landed. */
  startedAt: number | null;
  doneAt: number | null;
}

/** Session cache of layouts per `${trace_id}\0${kind}` (spec: session only). */
const layoutCache = new Map<string, LayoutEntry>();
const LAYOUT_CACHE_MAX = 8;

/** Test hook: forget every cached layout. */
export function clearBrainLayoutCache(): void {
  layoutCache.clear();
}

interface ColourEntry {
  /** Full point-order RGBA (straight alpha); unrecorded ranges are left zero. */
  rgba: Uint8ClampedArray;
  /** [offset, count] runs to draw as unrecorded grey. */
  grey: [number, number][];
  position: number;
}

interface InFlight {
  key: string;
  ctrl: AbortController;
  startedAt: number;
  /** Settles (never rejects) once the response is handled. */
  done: Promise<void>;
}

const isAbort = (e: unknown): boolean =>
  (e as { name?: string } | null)?.name === "AbortError";

export class BrainController {
  private kind: string | null = null;
  private widths: (number | null)[] = [];
  private offsets: number[] = [];
  private total = 0;
  private pos: Float32Array = new Float32Array(0);
  private layout: LayoutEntry | null = null;
  private layoutCtrl: AbortController | null = null;

  private params: ColourParams | null = null;
  private latestKey: string | null = null;
  private readonly colourCache = new Map<string, ColourEntry>();
  private readonly inflight = new Map<string, InFlight>();
  private shownKey: string | null = null;
  private shownPosition: number | null = null;
  private shownGrey: [number, number][] = [];
  private lastStepMs: number | null = null;
  private destroyed = false;
  private refused = false;
  private map: NatlasMap | null = null;
  /** The parts layout for the current kind, when the map applies to it. */
  private parts: PartsLayout | null = null;
  private partsCache: {
    map: NatlasMap;
    key: string;
    layout: PartsLayout;
  } | null = null;
  private groupMode: "parts" | "blocks" = "parts";

  constructor(
    private readonly provider: TraceProvider,
    private readonly summary: TraceSummary,
    private readonly renderer: BrainRendererLike,
    private readonly opts: BrainControllerOpts,
  ) {}

  // ---- layout -------------------------------------------------------------

  /** recolour: false while hidden; the canvas re-applies colour params when shown. */
  setKind(kind: string, opts: { recolour?: boolean } = {}): void {
    if (this.destroyed || kind === this.kind) return;
    this.layoutCtrl?.abort();
    this.layoutCtrl = null;
    this.kind = kind;
    const { summary } = this;
    this.widths = componentWidths(
      summary.model.components,
      kind,
      summary.manifest.model.num_layers,
    );
    this.offsets = [];
    let o = 0;
    for (const w of this.widths) {
      this.offsets.push(o);
      o += w ?? 0;
    }
    this.total = o;

    // A crafted file can declare huge widths: refuse before allocating anything.
    const max = Math.min(MAX_BRAIN_POINTS, this.opts.maxPoints ?? Infinity);
    this.refused = o > max;
    if (this.refused) {
      this.widths = [];
      this.offsets = [];
      this.total = 0;
      this.layout = null;
      this.parts = null;
      this.shownKey = null;
      this.shownPosition = null;
      for (const f of this.inflight.values()) f.ctrl.abort();
      this.inflight.clear();
      this.changed();
      return;
    }

    const key = `${summary.manifest.trace_id}\0${summary.digest ?? ""}\0${kind}`;
    let entry = layoutCache.get(key);
    if (entry) {
      layoutCache.delete(key);
    } else {
      const n = this.widths.length;
      entry = {
        xy: Array.from({ length: n }, () => null),
        status: Array.from({ length: n }, () => undefined),
        startedAt: null,
        doneAt: null,
      };
    }
    layoutCache.set(key, entry);
    while (layoutCache.size > LAYOUT_CACHE_MAX)
      layoutCache.delete(layoutCache.keys().next().value!);
    this.layout = entry;
    this.parts = this.partsFor(this.map);
    this.pos = this.parts?.positions ?? buildPositions(this.widths, entry.xy);
    this.renderer.setPositions(this.pos);
    this.renderer.setGroups(this.currentGroups());
    // A new point count reset the colour texture; the colour key includes the kind anyway.
    this.shownKey = null;
    this.shownPosition = null;
    this.shownGrey = [];
    this.changed();
    this.startLayout();
    if (this.params && opts.recolour !== false)
      this.setColourParams(this.params);
  }

  /** Requests the block layout's missing layers, unless parts are shown. */
  private startLayout(): void {
    const entry = this.layout;
    if (this.parts || !entry || this.kind === null || this.layoutCtrl) return;
    const pending = this.widths.some(
      (w, l) => w != null && entry.status[l] === undefined,
    );
    if (!pending) return;
    const ctrl = new AbortController();
    this.layoutCtrl = ctrl;
    void this.runLayout(this.kind, entry, ctrl.signal).finally(() => {
      if (this.layoutCtrl === ctrl) this.layoutCtrl = null;
    });
  }

  /** The parts layout of `map` for the current kind, or null if it does not apply. */
  private partsFor(map: NatlasMap | null): PartsLayout | null {
    if (!map || this.refused || this.kind === null) return null;
    const have = map.model.widths;
    if (
      have.length !== this.widths.length ||
      this.widths.some((w, l) => w !== have[l])
    )
      return null;
    const key = this.widths.join(",");
    const c = this.partsCache;
    if (c && c.map === map && c.key === key) return c.layout;
    const layout = partsLayout(map, this.widths);
    this.partsCache = { map, key, layout };
    return layout;
  }

  /**
   * Sets the neuron map (null for none). It applies only when its widths are
   * the current kind's; then points move to their parts and the block layout
   * stops. Clearing it brings the block layout back, resuming any layers
   * still missing.
   */
  setMap(map: NatlasMap | null): void {
    if (this.destroyed || map === this.map) return;
    this.map = map;
    if (this.kind === null || this.refused || !this.layout) return;
    const parts = this.partsFor(map);
    if (parts === this.parts) return;
    this.parts = parts;
    if (parts) {
      this.layoutCtrl?.abort();
      this.layoutCtrl = null;
    }
    const prev = this.pos;
    const next =
      parts?.positions ?? buildPositions(this.widths, this.layout.xy);
    this.pos = next;
    const ease = this.opts.reducedMotion() ? 0 : EASE_MS;
    if (ease > 0 && prev.length === next.length)
      this.renderer.setPositions(next, prev, ease);
    else this.renderer.setPositions(next);
    this.renderer.setGroups(this.currentGroups());
    this.changed();
    this.startLayout();
  }

  /** Whether groups are parts (the default with a map) or blocks ("Show block"). */
  setGroupMode(mode: "parts" | "blocks"): void {
    if (this.destroyed || mode === this.groupMode) return;
    this.groupMode = mode;
    if (this.parts) this.renderer.setGroups(this.currentGroups());
  }

  private currentGroups(): Uint16Array {
    return this.parts && this.groupMode === "parts"
      ? this.parts.groups
      : this.blockGroups();
  }

  /** True when the map applies and points sit by part. */
  get partsApplied(): boolean {
    return this.parts !== null;
  }

  /** The applied parts layout (anchors, patches, part per point), or null. */
  get partsLayout(): PartsLayout | null {
    return this.parts;
  }

  /** The part of a point when a map applies, else −1. */
  partOf(i: number): number {
    const g = this.parts?.groups;
    return g && Number.isInteger(i) && i >= 0 && i < g.length ? g[i]! : -1;
  }

  private async runLayout(
    kind: string,
    entry: LayoutEntry,
    signal: AbortSignal,
  ): Promise<void> {
    entry.startedAt ??= this.opts.now();
    for (let l = 0; l < this.widths.length; l++) {
      const width = this.widths[l];
      if (width == null || entry.status[l] !== undefined) continue;
      // Colours come first, briefly: see colourSettled.
      await this.colourSettled();
      if (signal.aborted) return;
      let status: LayerStatus;
      let xy: Float32Array | null = null;
      try {
        const r = await this.provider.getBrainLayout(
          { kind, layer: l },
          signal,
        );
        if (signal.aborted) return;
        xy = r.xy && r.xy.length >= width * 2 ? r.xy : null;
        status = r.reason ?? (xy ? "ok" : "failed");
      } catch (e) {
        if (signal.aborted || isAbort(e)) return;
        status = "failed";
      }
      entry.xy[l] = xy;
      entry.status[l] = status;
      if (xy) this.landLayer(l, entry);
      else this.changed();
    }
    entry.doneAt ??= this.opts.now();
    this.changed();
  }

  /** Moves one layer's points from placeholder to layout, easing unless reduced motion. */
  private landLayer(layer: number, entry: LayoutEntry): void {
    const only = this.widths.map((w, l) => (l === layer ? w : 0));
    const layouts = this.widths.map((_, l) =>
      l === layer ? entry.xy[l]! : null,
    );
    const pts = buildPositions(only, layouts);
    const prev = this.pos;
    const next = prev.slice();
    next.set(pts, this.offsets[layer]! * 3);
    this.pos = next;
    const ease = this.opts.reducedMotion() ? 0 : EASE_MS;
    if (ease > 0) this.renderer.setPositions(next, prev, ease);
    else this.renderer.setPositions(next);
    this.changed();
  }

  /** Each point's block index, in point order: the renderer's band groups. */
  private blockGroups(): Uint16Array {
    const g = new Uint16Array(this.total);
    this.widths.forEach((w, l) => {
      if (w) g.fill(l, this.offsets[l]!, this.offsets[l]! + w);
    });
    return g;
  }

  layoutProgress(): LayoutProgress {
    if (this.parts) {
      const total = this.widths.filter((w) => w != null).length;
      return { done: total, total, tooFew: [] };
    }
    const entry = this.layout;
    let done = 0;
    let total = 0;
    const tooFew: number[] = [];
    this.widths.forEach((w, l) => {
      if (w == null) return;
      total++;
      const s = entry?.status[l];
      if (s !== undefined) done++;
      if (s === "too-few-tokens") tooFew.push(l);
    });
    return { done, total, tooFew };
  }

  /** Milliseconds from the first layout request to the last layer, once done. */
  layoutMs(): number | null {
    const e = this.layout;
    return e && e.startedAt !== null && e.doneAt !== null
      ? e.doneAt - e.startedAt
      : null;
  }

  // ---- colours ------------------------------------------------------------

  private colourKey(p: ColourParams, position = p.position): string {
    return [
      this.kind,
      position,
      p.transform,
      p.palette,
      p.scaleMode,
      p.dimTemplates ? 1 : 0,
    ].join("|");
  }

  setColourParams(p: ColourParams): void {
    if (this.destroyed) return;
    this.params = p;
    if (this.kind === null || this.refused) return;
    const key = this.colourKey(p);
    const nextKey =
      p.position + 1 < this.summary.tokens.length
        ? this.colourKey(p, p.position + 1)
        : null;
    this.latestKey = key;
    // Anything not wanted now (the latest or its prefetch) is superseded.
    for (const [k, f] of this.inflight)
      if (k !== key && k !== nextKey) {
        f.ctrl.abort();
        this.inflight.delete(k);
      }
    const hit = this.colourCache.get(key);
    if (hit) {
      this.touch(key, hit);
      if (this.shownKey !== key) {
        this.apply(key, hit);
        this.lastStepMs = 0;
      }
      this.prefetch(p);
      return;
    }
    if (!this.inflight.has(key)) this.fetch(key, p, p.position);
  }

  private prefetch(p: ColourParams): void {
    const next = p.position + 1;
    if (next >= this.summary.tokens.length) return;
    const key = this.colourKey(p, next);
    if (this.colourCache.has(key) || this.inflight.has(key)) return;
    this.fetch(key, p, next);
  }

  private fetch(key: string, p: ColourParams, position: number): void {
    const kind = this.kind!;
    const ctrl = new AbortController();
    const f: InFlight = {
      key,
      ctrl,
      startedAt: this.opts.now(),
      done: Promise.resolve(),
    };
    this.inflight.set(key, f);
    f.done = this.provider
      .getNeuronColours(
        {
          kind,
          position,
          transform: p.transform,
          palette: p.palette,
          scaleMode: p.scaleMode,
          dimTemplates: p.dimTemplates,
        },
        ctrl.signal,
      )
      .then(
        (res) => {
          if (this.inflight.get(key) === f) this.inflight.delete(key);
          if (this.destroyed || ctrl.signal.aborted || kind !== this.kind)
            return;
          const entry = this.pack(res);
          this.touch(key, entry);
          if (key === this.latestKey) {
            this.apply(key, entry);
            this.lastStepMs = this.opts.now() - f.startedAt;
            if (this.params) this.prefetch(this.params);
          }
        },
        (e: unknown) => {
          if (this.inflight.get(key) === f) this.inflight.delete(key);
          if (!isAbort(e) && !ctrl.signal.aborted && !this.destroyed)
            console.warn("brain colours failed", e);
        },
      );
  }

  /**
   * Lets the first colours of a kind go ahead of the layout: resolves once
   * colours are on screen, or no request for the latest colours is in
   * flight, or after COLOUR_GATE_MS. The cap matters during playback, where
   * every step supersedes a slow request and none might ever land.
   */
  private async colourSettled(): Promise<void> {
    if (this.shownKey !== null) return;
    const f = this.latestKey ? this.inflight.get(this.latestKey) : undefined;
    if (!f) return;
    let timer = 0;
    await Promise.race([
      f.done,
      new Promise<void>((r) => {
        timer = setTimeout(r, COLOUR_GATE_MS) as unknown as number;
      }),
    ]);
    clearTimeout(timer);
  }

  /** Lays the worker's per-layer colours out in point order. */
  private pack(res: NeuronColours): ColourEntry {
    const kind = this.kind!;
    const statsLayers = (this.summary.stats.kinds[kind]?.layers ?? [])
      .map((l) => l.layer)
      .sort((a, b) => a - b);
    const rgba = new Uint8ClampedArray(this.total * 4);
    const recorded = this.widths.map(() => false);
    res.layers.forEach((l, i) => {
      const layer = statsLayers[i];
      if (layer === undefined || !l.recorded) return;
      const w = this.widths[layer];
      if (w == null) return;
      recorded[layer] = true;
      const n = Math.min(w, l.width) * 4;
      rgba.set(l.rgba.subarray(0, n), this.offsets[layer]! * 4);
    });
    const grey: [number, number][] = [];
    this.widths.forEach((w, l) => {
      if (w && !recorded[l]) grey.push([this.offsets[l]!, w]);
    });
    return { rgba, grey, position: res.position };
  }

  private apply(key: string, e: ColourEntry): void {
    // One upload for the whole cloud, then grey over unrecorded layers.
    const layersWithPoints = this.widths.filter((w) => w).length;
    if (e.grey.length < layersWithPoints) this.renderer.setColours(0, e.rgba);
    for (const [o, n] of e.grey) this.renderer.setGrey(o, n);
    this.shownKey = key;
    this.shownPosition = e.position;
    this.shownGrey = e.grey;
    this.changed();
  }

  private touch(key: string, e: ColourEntry): void {
    this.colourCache.delete(key);
    this.colourCache.set(key, e);
    while (this.colourCache.size > COLOUR_CACHE_SIZE)
      this.colourCache.delete(this.colourCache.keys().next().value!);
  }

  /** True when the current kind has too many neurons to draw. */
  get tooMany(): boolean {
    return this.refused;
  }

  /** Position whose colours are on screen, or null. */
  get colouredPosition(): number | null {
    return this.shownPosition;
  }

  /** Layers drawn as unrecorded grey at the shown position. */
  get greyLayers(): number[] {
    const out: number[] = [];
    for (const [o] of this.shownGrey) {
      const l = this.offsets.indexOf(o);
      if (l >= 0) out.push(l);
    }
    return out;
  }

  /** Milliseconds from the latest colour request to its upload (0 for a cache hit). */
  get stepMs(): number | null {
    return this.lastStepMs;
  }

  // ---- point order ----------------------------------------------------------

  get points(): number {
    return this.total;
  }

  get layers(): number {
    return this.widths.length;
  }

  /** Target positions (3 floats per point). Do not mutate. */
  get positions(): Float32Array {
    return this.pos;
  }

  /** First point and point count of a layer, or null if it has none. */
  layerRange(layer: number): { offset: number; width: number } | null {
    const w = this.widths[layer];
    return w ? { offset: this.offsets[layer]!, width: w } : null;
  }

  /**
   * The group a point belongs to, as set on the renderer by `setGroups`: its
   * part when a map applies (unless block groups were asked for), else its
   * block. −1 when the index is out of range.
   */
  groupOf(i: number): number {
    if (this.parts && this.groupMode === "parts") return this.partOf(i);
    return this.pointToCell(i)?.layer ?? -1;
  }

  pointToCell(i: number): { layer: number; unit: number } | null {
    if (!Number.isInteger(i) || i < 0 || i >= this.total) return null;
    // Binary search the last layer whose offset ≤ i and that has points.
    let lo = 0;
    let hi = this.offsets.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.offsets[mid]! <= i) lo = mid;
      else hi = mid - 1;
    }
    while (lo > 0 && !this.widths[lo]) lo--;
    return { layer: lo, unit: i - this.offsets[lo]! };
  }

  cellToPoint(layer: number, unit: number): number {
    const w = this.widths[layer];
    if (!w || !Number.isInteger(unit) || unit < 0 || unit >= w) return -1;
    return this.offsets[layer]! + unit;
  }

  private changed(): void {
    if (!this.destroyed) this.opts.onChange?.();
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.layoutCtrl?.abort();
    for (const f of this.inflight.values()) f.ctrl.abort();
    this.inflight.clear();
    this.colourCache.clear();
  }
}
