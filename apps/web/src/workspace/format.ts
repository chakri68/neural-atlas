import type { TraceSummary } from "../trace/provider";

/** Sign plus 4 significant figures, with a true minus (U+2212): "+2.480", "−0.01234". */
export function formatValue(v: number): string {
  if (!Number.isFinite(v)) return "non-finite";
  const s = Math.abs(v).toPrecision(4);
  return `${v < 0 || Object.is(v, -0) ? "−" : "+"}${s}`;
}

function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

/** Nearest IEEE half-precision value (for finite `x`). */
export function roundFloat16(x: number): number {
  const a = Math.abs(x);
  if (a === 0 || !Number.isFinite(a)) return x;
  if (a >= 65520) return x < 0 ? -Infinity : Infinity;
  const e = Math.max(Math.floor(Math.log2(a)), -14);
  const ulp = 2 ** (e - 10);
  return Math.sign(x) * roundHalfEven(a / ulp) * ulp;
}

/**
 * The shortest decimal that reads back as exactly the stored value: for float16 storage the
 * shortest that rounds to the same half float, otherwise (float32) to the same single float.
 * Same sign convention as `formatValue` (U+2212 for minus).
 */
export function formatStored(v: number, dtype: string): string {
  if (!Number.isFinite(v)) return "non-finite";
  const half = dtype === "float16";
  const round = half ? roundFloat16 : Math.fround;
  const max = half ? 5 : 9;
  const a = Math.abs(v);
  let s = a.toPrecision(max);
  for (let p = 1; p <= max; p++) {
    const t = a.toPrecision(p);
    if (round(Number(t)) === round(a)) {
      s = t;
      break;
    }
  }
  const [mant = "", exp] = s.split("e");
  const trimmed = mant.includes(".") ? mant.replace(/\.?0+$/, "") : mant;
  return `${v < 0 || Object.is(v, -0) ? "−" : "+"}${trimmed}${exp ? `e${exp}` : ""}`;
}

export const blockName = (layer: number): string =>
  `Block ${String(layer).padStart(2, "0")}`;

export const kindLabel = (kind: string): string =>
  kind === "mlp.intermediate" ? "MLP neurons" : kind;

/** The 9-level percentile table for a layer: same choice the worker makes for colouring. */
export function layerPct(
  summary: TraceSummary,
  kind: string,
  layer: number,
  shared: boolean,
): readonly number[] {
  const k = summary.stats.kinds[kind];
  const l = k?.layers.find((x) => x.layer === layer);
  const own = l?.percentiles_content ?? l?.percentiles_all;
  return (shared ? (k?.shared_content_percentiles ?? own) : own) ?? [];
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  const units = ["KiB", "MiB", "GiB"];
  let v = n / 1024;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(v < 10 ? 2 : 1)} ${units[i]}`;
}
