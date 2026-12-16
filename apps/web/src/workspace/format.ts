import type { TraceSummary } from "../trace/provider";

/** Sign plus 4 significant figures, with a true minus (U+2212): "+2.480", "−0.01234". */
export function formatValue(v: number): string {
  if (!Number.isFinite(v)) return "non-finite";
  const s = Math.abs(v).toPrecision(4);
  return `${v < 0 || Object.is(v, -0) ? "−" : "+"}${s}`;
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
