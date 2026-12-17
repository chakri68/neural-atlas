/**
 * Copy and small queries for a map's parts: label text, tooltip lines,
 * hover and inspector lines, ranking by activity and a part's members.
 * Exact strings come from the M9 spec.
 */
import { blockName } from "../workspace/format";
import { decodedNeurons, type NatlasMap, type NatlasMapPart } from "./mapFile";

/** Tag phrases, as in the bench's naming (python/neural_atlas/mapping/naming.py). */
const PHRASES: Record<string, string> = {
  arithmetic: "numbers and arithmetic",
  code: "programming code",
  geography: "places and geography",
  french: "French text",
  spanish: "Spanish text",
  emotion: "feelings and emotion",
  "dates-time": "dates and time",
  "lists-formatting": "lists and formatting",
  science: "science",
  dialogue: "dialogue and conversation",
  "names-people": "people's names",
};
const FIRES_MAX = 3;
/** Probe prompts in a tooltip are cut to this many characters. */
const PROMPT_MAX = 90;
const LIFT_MIN = 0.5;

export const mapCaption = (n: number): string =>
  `Illustrative shape. Regions are groups of neurons that fired together on ${n} probe prompts; names are guesses from those prompts. Brightness is the value at the selected token.`;

/** The part's name, or `auto: <auto name>` while unreviewed. */
export function partLabel(p: NatlasMapPart): string {
  const name = p.name ?? p.auto_name;
  return p.reviewed ? name : `auto: ${name}`;
}

/** Up to 3 tags with lift ≥ 0.5, else up to 3 top tokens; nothing for Quiet. */
export function firesMostOn(map: NatlasMap, id: number): string[] {
  const p = map.parts[id];
  if (!p || id === map.settings.k) return [];
  const tags = Object.entries(p.tag_lift)
    .filter(([, v]) => v >= LIFT_MIN)
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))
    .slice(0, FIRES_MAX)
    .map(([t]) => PHRASES[t] ?? t);
  return tags.length > 0
    ? tags
    : p.top_tokens.slice(0, FIRES_MAX).map((t) => `'${t}'`);
}

const clip = (s: string): string => {
  const flat = s.replace(/\s+/g, " ").trim();
  return flat.length > PROMPT_MAX
    ? `${flat.slice(0, PROMPT_MAX - 1).trimEnd()}…`
    : flat;
};

/** Lines of a part label's tooltip. */
export function partTooltipLines(map: NatlasMap, id: number): string[] {
  const p = map.parts[id];
  if (!p) return [];
  const blocks = p.blocks
    .map((n, l) => ({ n, l }))
    .filter((b) => b.n > 0)
    .sort((a, b) => b.n - a.n || a.l - b.l)
    .slice(0, 3)
    .map((b) => blockName(b.l));
  const fires = firesMostOn(map, id);
  return [
    `${p.size.toLocaleString("en-US")} neurons`,
    ...(blocks.length > 0 ? [`Top blocks: ${blocks.join(", ")}`] : []),
    ...p.top_prompts.slice(0, 3).map((q) => `“${clip(q.prompt)}”`),
    ...(fires.length > 0 ? [`Fires most on: ${fires.join(", ")}`] : []),
    `From ${map.probe_set.count} probe prompts`,
  ];
}

/** Point index of (layer, unit) in the map's order, or −1. */
function pointIndex(map: NatlasMap, layer: number, unit: number): number {
  const w = map.model.widths;
  if (!Number.isInteger(layer) || layer < 0 || layer >= w.length) return -1;
  const width = w[layer] ?? 0;
  if (!Number.isInteger(unit) || unit < 0 || unit >= width) return -1;
  let o = 0;
  for (let l = 0; l < layer; l++) o += w[l] ?? 0;
  return o + unit;
}

/** The part and confidence of one neuron, or null when the map has no such neuron. */
export function partOfCell(
  map: NatlasMap,
  layer: number,
  unit: number,
): { part: number; confidence: number } | null {
  const i = pointIndex(map, layer, unit);
  if (i < 0) return null;
  const n = decodedNeurons(map);
  return {
    part: n.part[i]!,
    confidence: Math.round(n.confidence[i]! * 255) / 255,
  };
}

/** Hover card lines: `Part: <name>` and `Block NN`. */
export function hoverPartLines(
  map: NatlasMap,
  layer: number,
  unit: number,
): string[] {
  const c = partOfCell(map, layer, unit);
  const p = c ? map.parts[c.part] : undefined;
  return p ? [`Part: ${partLabel(p)}`, blockName(layer)] : [];
}

/** Inspector line: `Part: <name> (confidence 0.82)`. */
export function inspectorPartLine(
  map: NatlasMap,
  layer: number,
  unit: number,
): string | null {
  const c = partOfCell(map, layer, unit);
  const p = c ? map.parts[c.part] : undefined;
  return p && c
    ? `Part: ${partLabel(p)} (confidence ${c.confidence.toFixed(2)})`
    : null;
}

/** Part ids by activity, highest first (ties by id); parts with no recorded members (NaN) are left out. */
export function rankParts(activity: Float32Array, n: number): number[] {
  const ids: number[] = [];
  activity.forEach((v, id) => {
    if (Number.isFinite(v)) ids.push(id);
  });
  ids.sort((a, b) => activity[b]! - activity[a]! || a - b);
  return ids.slice(0, n);
}

export interface Member {
  layer: number;
  unit: number;
  confidence: number;
}

/** A part's `n` most confident neurons, best first (ties in point order). */
export function topMembers(map: NatlasMap, id: number, n: number): Member[] {
  const nr = decodedNeurons(map);
  const best: { i: number; c: number }[] = [];
  const len = nr.part.length;
  for (let i = 0; i < len; i++) {
    if (nr.part[i] !== id) continue;
    const c = nr.confidence[i]!;
    if (best.length === n && c <= best[n - 1]!.c) continue;
    let k = best.length;
    while (k > 0 && best[k - 1]!.c < c) k--;
    best.splice(k, 0, { i, c });
    if (best.length > n) best.pop();
  }
  const w = map.model.widths;
  return best.map(({ i, c }) => {
    let layer = 0;
    let o = 0;
    while (layer < w.length && i >= o + (w[layer] ?? 0)) {
      o += w[layer] ?? 0;
      layer++;
    }
    return { layer, unit: i - o, confidence: Math.round(c * 255) / 255 };
  });
}
