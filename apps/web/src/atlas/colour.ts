/** Colour transforms and palettes. `toUnit` mirrors python/neural_atlas/analysis/stats.py:to_unit. */

export type Transform = "linear" | "symlog" | "percentile";
export type Palette = "sequential" | "diverging";

export const PCT_LEVELS = [1, 5, 25, 50, 75, 95, 99, 99.9, 100] as const;
export const NONFINITE_RGB = [0xff, 0x6a, 0x2b] as const;

const HIST_MIN = 1e-6;
const P50 = 3;
const P99 = 6;
const P999 = 7;
const MAX = 8;

type Rgb = readonly [number, number, number];

const SEQUENTIAL_STOPS: Rgb[] = [
  [0, 0, 0],
  [38, 20, 4],
  [96, 52, 0],
  [166, 100, 0],
  [255, 176, 0],
  [255, 231, 170],
];
const NEGATIVE_STOPS: Rgb[] = [
  [0, 0, 0],
  [30, 28, 25],
  [70, 66, 58],
  [139, 133, 116],
  [200, 195, 183],
  [236, 231, 218],
];

/** Map |x| to [0, 1] with the per-layer 9-level percentile table `pct`. */
export function toUnit(
  absx: number,
  transform: Transform,
  pct: readonly number[],
): number {
  const v = Math.abs(absx);
  const top = pct[MAX] ?? 0;
  if (transform === "linear") {
    const scale = pct[P99] ?? 0;
    if (scale <= 0) return 0;
    return Math.min(Math.max(v / scale, 0), 1);
  }
  if (top <= 0) return 0;
  if (transform === "symlog") {
    const p999 = pct[P999] ?? 0;
    const ceiling = p999 > 0 ? p999 : top;
    const p50 = pct[P50] ?? 0;
    const c = p50 > 0 ? p50 : HIST_MIN;
    const u = Math.log1p(v / c) / Math.log1p(ceiling / c);
    return Math.min(Math.max(u, 0), 1);
  }
  if (v === 0) return 0;
  if (v >= top) return 1;
  // Piecewise-linear through (0,0) then (pct[i], PCT_LEVELS[i]/100), like np.interp.
  const xs = [0, ...pct];
  const fs = [0, ...PCT_LEVELS.map((l) => l / 100)];
  let j = 0;
  for (let k = 0; k < xs.length - 1; k++) {
    if (xs[k]! <= v) j = k;
    else break;
  }
  const x0 = xs[j]!;
  const x1 = xs[j + 1]!;
  const f0 = fs[j]!;
  const f1 = fs[j + 1]!;
  return x1 === x0 ? f0 : f0 + ((f1 - f0) * (v - x0)) / (x1 - x0);
}

function ramp(stops: Rgb[], n: number): number[][] {
  const out: number[][] = [];
  for (let i = 0; i < n; i++) {
    const t = (i / (n - 1)) * (stops.length - 1);
    const k = Math.min(Math.floor(t), stops.length - 2);
    const f = t - k;
    const a = stops[k]!;
    const b = stops[k + 1]!;
    out.push([0, 1, 2].map((ch) => Math.round(a[ch]! + (b[ch]! - a[ch]!) * f)));
  }
  return out;
}

/** 256 RGBA entries (sequential), or 512 (diverging: negative half first, black at 255/256). */
export function buildLut(palette: Palette): Uint8Array {
  const pos = ramp(SEQUENTIAL_STOPS, 256);
  const entries =
    palette === "sequential"
      ? pos
      : [...ramp(NEGATIVE_STOPS, 256).reverse(), ...pos];
  const lut = new Uint8Array(entries.length * 4);
  entries.forEach((rgb, i) => {
    lut.set([rgb[0]!, rgb[1]!, rgb[2]!, 255], i * 4);
  });
  return lut;
}

const LUTS: Partial<Record<Palette, Uint8Array>> = {};
const lutFor = (p: Palette): Uint8Array => (LUTS[p] ??= buildLut(p));

export interface ColouriseOpts {
  transform: Transform;
  palette: Palette;
  pct: readonly number[];
  /** Alpha multiplier; 1 (default) is no dimming. */
  dim?: number;
  /** 1 = empty trailing cell (transparent), 0 = data. */
  empty?: Uint8Array;
}

/** Write RGBA for each value into `out` (length >= 4 * values.length). */
export function colourise(
  values: Float32Array,
  out: Uint8ClampedArray,
  opts: ColouriseOpts,
): void {
  const { transform, palette, pct, empty } = opts;
  const alpha = Math.round(255 * (opts.dim ?? 1));
  const lut = lutFor(palette);
  for (let i = 0; i < values.length; i++) {
    const o = i * 4;
    if (empty?.[i]) {
      out[o] = out[o + 1] = out[o + 2] = out[o + 3] = 0;
      continue;
    }
    const x = values[i]!;
    if (!Number.isFinite(x)) {
      out[o] = NONFINITE_RGB[0];
      out[o + 1] = NONFINITE_RGB[1];
      out[o + 2] = NONFINITE_RGB[2];
      out[o + 3] = alpha;
      continue;
    }
    const k = Math.round(toUnit(Math.abs(x), transform, pct) * 255);
    const idx = palette === "diverging" ? (x < 0 ? 255 - k : 256 + k) : k;
    out[o] = lut[idx * 4]!;
    out[o + 1] = lut[idx * 4 + 1]!;
    out[o + 2] = lut[idx * 4 + 2]!;
    out[o + 3] = alpha;
  }
}

/** Symlog parameters for an overview row: median and max of RMS over content positions. */
export function overviewRowScale(
  rms: (number | null)[],
  contentMask: boolean[],
): { c: number; top: number } {
  const vals: number[] = [];
  rms.forEach((v, i) => {
    if (contentMask[i] && v !== null && Number.isFinite(v)) vals.push(v);
  });
  if (vals.length === 0) return { c: 0, top: 0 };
  vals.sort((a, b) => a - b);
  const m = vals.length >> 1;
  const c = vals.length % 2 ? vals[m]! : (vals[m - 1]! + vals[m]!) / 2;
  return { c, top: vals[vals.length - 1]! };
}

const sig3 = (x: number): string => String(Number(x.toPrecision(3)));

/** Legend chip text; `shared` is true when Compare layers is on. */
export function legendText(
  transform: Transform,
  pct: readonly number[],
  shared: boolean,
): string {
  const scope = shared ? "shared" : "per layer";
  if (transform === "percentile") return `Scale: ${scope} · percentile rank`;
  if (transform === "linear")
    return `Scale: ${scope} · linear top = p99 ${sig3(pct[P99] ?? 0)}`;
  const top = pct[P999] ?? 0;
  const p50 = pct[P50] ?? 0;
  return `Scale: ${scope} · symlog c = p50 ${sig3(p50)}, top = p99.9 ${sig3(top > 0 ? top : (pct[MAX] ?? 0))}`;
}
