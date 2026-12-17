/**
 * Parts layout (M9): when a neuron map applies, the brain's regions are the
 * map's parts instead of block bands.
 *
 * Each body (cerebrum, cerebellum) has a square parameter rectangle, a
 * around the cross-section (−1 left lower edge, 0 top, 1 right lower edge)
 * and t front→back, both in [−1, 1]. Parts tile it as a squarified treemap
 * with area proportional to part size, then each cell gives up a groove on
 * every side that faces another cell (the body's own edges keep theirs).
 * The groove is SEAM of M8's (GROOVE of a block band's slot on that body),
 * in world units, so big and small parts get the same seam, wide enough to
 * read as a region boundary; it never takes more than GROOVE_CAP of a small cell's side. A few reweighting passes make the grooved patches, not the cells,
 * proportional to size.
 *
 * - Parts whose block histogram is centred in the last 12% of blocks go to
 *   the cerebellum; if none qualify, it takes the smallest parts up to about
 *   its 12% share. At least one part always stays on the cerebrum.
 * - Quiet (part id settings.k) takes the cerebrum's underside: a strip at
 *   the low end of each hemisphere (|a| near 1) along the whole length. An
 *   empty part gets no patch.
 * - Within a patch a neuron sits at its map uv, through the inverse
 *   concentric map, at its fixed per-point shell depth.
 */

import {
  cerebellumBlocks,
  concentricSquare,
  GROOVE,
  patchSquarePointIn,
  WAVE,
  pointDepth,
  surfacePoint,
  type Part,
  type Patch,
} from "./geometry";
import { decodedNeurons, type MapNeurons, type NatlasMap } from "./mapFile";

type Vec3 = [number, number, number];

/** A part's region: one rectangle, or two for Quiet (one per hemisphere). */
export interface PartPatch {
  part: Part;
  rects: Patch[];
}

export interface PartsLayout {
  /** xyz per point, in point order (layer, then index). */
  positions: Float32Array;
  /** Part id per point: the renderer's groups. */
  groups: Uint16Array;
  /** Label anchor per part id, on the surface at the patch centre; null for an empty part. */
  anchors: (Vec3 | null)[];
  /** Patch per part id; null for an empty part. */
  patches: (PartPatch | null)[];
}

const CEREBELLUM_SHARE = 0.12;
/** A Quiet strip never takes more than this much of a hemisphere's a range. */
const QUIET_MAX = 0.45;
const PASSES = 16;
/** Most of a cell's side one groove may take. */
const GROOVE_CAP = 0.25;
/**
 * Seams between parts are this many M8 grooves wide: a single block groove
 * reads as texture on a patch this big, so regions would not show.
 */
export const SEAM = 5;
const EPS = 1e-9;

interface PartLike {
  size: number;
  blocks: readonly number[];
}

/** Which body each part sits on; null for an empty part. `quiet` is the Quiet part's id. */
export function assignBodies(
  parts: readonly PartLike[],
  quiet: number,
  layers: number,
): (Part | null)[] {
  const out: (Part | null)[] = parts.map((p) =>
    p.size > 0 ? "cerebrum" : null,
  );
  if (cerebellumBlocks(layers) === 0) return out;
  const live = parts
    .map((p, id) => ({ id, p }))
    .filter(({ id, p }) => id !== quiet && p.size > 0);
  if (live.length < 2) return out;
  const total = live.reduce((s, x) => s + x.p.size, 0);
  const centre = (b: readonly number[]): number => {
    let s = 0;
    let n = 0;
    b.forEach((c, l) => {
      s += c * (l + 0.5);
      n += c;
    });
    return n > 0 ? s / n / layers : 0;
  };
  let pick = live.filter(({ p }) => centre(p.blocks) >= 1 - CEREBELLUM_SHARE);
  // Too many late parts would starve the cerebrum: use the size rule instead.
  if (
    pick.length === live.length ||
    pick.reduce((s, x) => s + x.p.size, 0) > total / 2
  )
    pick = [];
  if (pick.length === 0) {
    const bySize = [...live].sort((x, y) => x.p.size - y.p.size || y.id - x.id);
    let used = 0;
    for (const x of bySize.slice(0, -1)) {
      if (pick.length > 0 && used + x.p.size > CEREBELLUM_SHARE * total) break;
      pick.push(x);
      used += x.p.size;
    }
  }
  for (const { id } of pick) out[id] = "cerebellum";
  return out;
}

interface Rect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

const worst = (row: number[], side: number): number => {
  let s = 0;
  let max = 0;
  let min = Infinity;
  for (const r of row) {
    s += r;
    max = Math.max(max, r);
    min = Math.min(min, r);
  }
  const s2 = s * s;
  const w2 = side * side;
  return Math.max((w2 * max) / s2, s2 / (w2 * min));
};

/** Squarified treemap (Bruls et al.) of positive weights, in the given order, over `r`. */
export function squarify(weights: readonly number[], r: Rect): Rect[] {
  const out: Rect[] = new Array(weights.length);
  const total = weights.reduce((s, w) => s + w, 0);
  const free = { ...r };
  const area = (r.x1 - r.x0) * (r.y1 - r.y0);
  const areas = weights.map((w) => (w / total) * area);
  let i = 0;
  while (i < areas.length) {
    const w = free.x1 - free.x0;
    const h = free.y1 - free.y0;
    const side = Math.min(w, h);
    const row = [areas[i]!];
    let j = i + 1;
    while (j < areas.length) {
      const next = [...row, areas[j]!];
      if (worst(next, side) > worst(row, side)) break;
      row.push(areas[j]!);
      j++;
    }
    const last = j === areas.length;
    const rowArea = row.reduce((s, a) => s + a, 0);
    if (w >= h) {
      // A column at the left, cells stacked in y.
      const thick = last ? w : rowArea / h;
      let y = free.y0;
      row.forEach((a, k) => {
        const y1 = k === row.length - 1 ? free.y1 : y + a / thick;
        out[i + k] = { x0: free.x0, x1: free.x0 + thick, y0: y, y1 };
        y = y1;
      });
      free.x0 += thick;
    } else {
      // A row at the bottom, cells side by side in x.
      const thick = last ? h : rowArea / w;
      let x = free.x0;
      row.forEach((a, k) => {
        const x1 = k === row.length - 1 ? free.x1 : x + a / thick;
        out[i + k] = { y0: free.y0, y1: free.y0 + thick, x0: x, x1 };
        x = x1;
      });
      free.y0 += thick;
    }
    i = j;
  }
  return out;
}

/** Arc length along a polyline of surface points. */
function arc(pts: Vec3[]): number {
  let s = 0;
  for (let i = 1; i < pts.length; i++)
    s += Math.hypot(
      pts[i]![0] - pts[i - 1]![0],
      pts[i]![1] - pts[i - 1]![1],
      pts[i]![2] - pts[i - 1]![2],
    );
  return s;
}

/** World length per unit of a and of t on a body, so treemap cells come out squarish on screen. */
const scaleCache = new Map<Part, { sa: number; st: number }>();
export function bodyScale(body: Part): { sa: number; st: number } {
  let s = scaleCache.get(body);
  if (!s) {
    const n = 32;
    const around: Vec3[] = [];
    const along: Vec3[] = [];
    for (let i = 0; i <= n; i++) {
      around.push(surfacePoint(body, 0.02 + (0.96 * i) / n, 0));
      along.push(surfacePoint(body, 0.5, -1 + (2 * i) / n));
    }
    s = { sa: arc(around) / 0.96, st: arc(along) / 2 };
    scaleCache.set(body, s);
  }
  return s;
}

/**
 * Shrinks a cell by the groove (ga in a, gt in t, capped at GROOVE_CAP of
 * the cell's side) on each side that is not on the edge of its container
 * (amin..amax around; t always spans the body, −1..1).
 */
function groove(
  body: Part,
  a0: number,
  a1: number,
  t0: number,
  t1: number,
  ga: number,
  gt: number,
  wave: number,
  amin = -1,
  amax = 1,
): Patch {
  const da = Math.min(ga, GROOVE_CAP * (a1 - a0));
  const dt = Math.min(gt, GROOVE_CAP * (t1 - t0));
  return {
    part: body,
    wave,
    a0: a0 <= amin + EPS ? a0 : a0 + da,
    a1: a1 >= amax - EPS ? a1 : a1 - da,
    t0: t0 <= -1 + EPS ? -1 : t0 + dt,
    t1: t1 >= 1 - EPS ? 1 : t1 - dt,
  };
}

const area = (r: Patch) => (r.a1 - r.a0) * (r.t1 - r.t0);

/**
 * Patches for the parts on one body. `quiet` (cerebrum only) gets the
 * underside strips. Weights are refined so grooved areas track sizes.
 */
function layBody(
  body: Part,
  ids: number[],
  sizes: readonly number[],
  quiet: number | null,
  bands: number,
): Map<number, PartPatch> {
  const out = new Map<number, PartPatch>();
  // Biggest first, ties by id: a fixed order across passes.
  const order = [...ids].sort((x, y) => sizes[y]! - sizes[x]! || x - y);
  const all = quiet === null ? order : [...order, quiet];
  if (all.length === 0) return out;
  const { sa, st } = bodyScale(body);
  const weight = new Map(all.map((id) => [id, sizes[id]!]));
  const sizeSum = all.reduce((s, id) => s + sizes[id]!, 0);

  // The groove: SEAM × GROOVE of an M8 band slot (2/bands of t) in world units, then per parameter.
  const slot = 2 / Math.max(1, bands);
  const g = SEAM * GROOVE * slot * st;
  const ga = g / sa;
  const gt = g / st;
  // One wave for the whole body, as small as M8's, so shared grooves stay parallel.
  const wave = WAVE * slot;
  const lay = (): Map<number, PartPatch> => {
    const m = new Map<number, PartPatch>();
    const wSum = all.reduce((s, id) => s + weight.get(id)!, 0);
    let w = 0;
    if (quiet !== null) {
      w =
        order.length === 0 ? 1 : Math.min(QUIET_MAX, weight.get(quiet)! / wSum);
      m.set(quiet, {
        part: body,
        // The seam to the other parts is cut from their side, so a thin strip keeps its width.
        rects: [
          groove(body, -1, -1 + w, -1, 1, 0, 0, wave),
          groove(body, 1 - w, 1, -1, 1, 0, 0, wave),
        ],
      });
    }
    // The other parts' container: inside the Quiet strips, less a whole seam.
    const amin = quiet !== null ? -1 + w + 2 * ga : -1;
    const amax = -amin;
    if (order.length > 0) {
      const cells = squarify(
        order.map((id) => weight.get(id)!),
        { x0: amin * sa, x1: amax * sa, y0: -st, y1: st },
      );
      order.forEach((id, k) => {
        const c = cells[k]!;
        m.set(id, {
          part: body,
          rects: [
            groove(
              body,
              c.x0 / sa,
              c.x1 / sa,
              c.y0 / st,
              c.y1 / st,
              ga,
              gt,
              wave,
              amin,
              amax,
            ),
          ],
        });
      });
    }
    return m;
  };

  // Reweight toward proportional grooved areas. A weight change can flip a
  // treemap row, so damp the steps and keep the best pass (worst error lowest).
  let m = lay();
  let best = m;
  let bestErr = Infinity;
  for (let pass = 0; pass <= PASSES; pass++) {
    const areas = new Map(
      all.map((id) => [id, m.get(id)!.rects.reduce((s, r) => s + area(r), 0)]),
    );
    const areaSum = [...areas.values()].reduce((s, a) => s + a, 0);
    let err = 0;
    for (const id of all) {
      const want = sizes[id]! / sizeSum;
      const got = areas.get(id)! / areaSum;
      err = Math.max(err, Math.abs(got / want - 1));
      if (got > 0) weight.set(id, weight.get(id)! * Math.sqrt(want / got));
    }
    if (err < bestErr) {
      bestErr = err;
      best = m;
    }
    if (pass < PASSES) m = lay();
  }
  m = best;
  for (const [id, p] of m) out.set(id, p);
  return out;
}

/** The patch per part id for a map's parts on `layers` blocks. */
export function partPatches(
  parts: readonly PartLike[],
  quiet: number,
  layers: number,
): (PartPatch | null)[] {
  const bodies = assignBodies(parts, quiet, layers);
  const sizes = parts.map((p) => p.size);
  const out: (PartPatch | null)[] = parts.map(() => null);
  for (const body of ["cerebrum", "cerebellum"] as const) {
    const ids = bodies.flatMap((b, id) =>
      b === body && id !== quiet ? [id] : [],
    );
    const q =
      body === "cerebrum" && bodies[quiet] === "cerebrum" ? quiet : null;
    const C = cerebellumBlocks(layers);
    const bands = body === "cerebrum" ? layers - C : C;
    for (const [id, p] of layBody(body, ids, sizes, q, bands)) out[id] = p;
  }
  return out;
}

/** The patch's label anchor: its (right-hand, for Quiet) rectangle's centre on the surface. */
function anchorOf(p: PartPatch): Vec3 {
  return patchSquarePointIn(p.rects[p.rects.length - 1]!, 0, 0, 0);
}

/**
 * Point positions and groups for a map that applies to `widths` (the same
 * widths as the map's; checked by the caller with matchMap).
 */
export function partsLayout(
  map: NatlasMap,
  widths: readonly (number | null)[],
  neurons: MapNeurons = decodedNeurons(map),
): PartsLayout {
  const quiet = map.settings.k;
  let total = 0;
  for (const w of widths) total += w ?? 0;
  // Sizes from the neurons themselves, so a part's patch exists whenever it has members.
  const counts = new Array<number>(map.parts.length).fill(0);
  for (let i = 0; i < total; i++) counts[neurons.part[i]!]!++;
  const patches = partPatches(
    map.parts.map((pp, id) => ({ size: counts[id]!, blocks: pp.blocks })),
    quiet,
    widths.length,
  );
  const positions = new Float32Array(total * 3);
  const groups = new Uint16Array(total);
  const p: Vec3 = [0, 0, 0];
  let i = 0;
  widths.forEach((w, l) => {
    for (let j = 0; j < (w ?? 0); j++, i++) {
      const id = neurons.part[i]!;
      groups[i] = id;
      const patch = patches[id];
      let u = neurons.uv[i * 2]!;
      let v = neurons.uv[i * 2 + 1]!;
      if (!Number.isFinite(u) || !Number.isFinite(v)) u = v = 0;
      const r2 = u * u + v * v;
      if (r2 > 1) {
        const r = Math.sqrt(r2);
        u /= r;
        v /= r;
      }
      const sq = concentricSquare(u, v);
      let sa = sq[0];
      const sb = sq[1];
      if (!patch) {
        // Unreachable for a map whose part sizes match its neurons; keep the point finite.
        positions.set(surfacePoint("cerebrum", 0, 0, 0, p), i * 3);
        continue;
      }
      let rect = patch.rects[0]!;
      if (patch.rects.length === 2) {
        // Quiet: the left half of the square goes to the left strip, the right half to the right.
        if (sa < 0) sa = 2 * sa + 1;
        else {
          rect = patch.rects[1]!;
          sa = 2 * sa - 1;
        }
      }
      patchSquarePointIn(rect, sa, sb, pointDepth(l, j), p);
      positions[i * 3] = p[0];
      positions[i * 3 + 1] = p[1];
      positions[i * 3 + 2] = p[2];
    }
  });
  return {
    positions,
    groups,
    anchors: patches.map((pp) => (pp ? anchorOf(pp) : null)),
    patches,
  };
}
