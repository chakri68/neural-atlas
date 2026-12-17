/**
 * Block label placement for the brain view.
 *
 * Labels sit just outside the shape's projected outline, never over it, so
 * they never cover dots (and never steal a dot's click). The bands' screen
 * centres decide the layout: when they spread more across than down, each
 * label goes above or below the outline at its band's screen x; otherwise
 * to its left or right at its band's screen y. Shown labels alternate
 * sides. The outline is taken from `hullSamples`: at the label's x (or y)
 * span, the anchor is the outermost projected sample, plus the gap.
 *
 * When labels would overlap, an even spread wins over greedy order: the
 * smallest stride k is chosen such that blocks 0, k, 2k, … all fit.
 *
 * With a map (M9) the same rules place one label per part: `samples` gives
 * each part's anchor points instead of a band's rim, and `box` is wider.
 */

import { NEAR } from "./camera";
import { hullSamples, labelAnchors } from "./geometry";

/** Label box in CSS px, and the gap between the anchor and the box. */
export const LABEL_BOX = { w: 76, h: 24, gap: 6 } as const;
/** Part labels carry names, so their box is wider (the text is cut to fit). */
export const PART_LABEL_BOX = { w: 168, h: 24, gap: 6 } as const;

export interface LabelBoxSize {
  w: number;
  h: number;
  gap: number;
}

type Vec3 = readonly [number, number, number];

export interface ScreenRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface PlaceOpts {
  /** World points whose projected mean is label i's centre; default: block i's band rim. */
  samples?(i: number): readonly Vec3[];
  box?: LabelBoxSize;
  /** Screen rects (CSS px) no label may cover, such as an overlaid panel; a label there is hidden. */
  avoid?: readonly ScreenRect[];
}

export type TipCorner = "top-left" | "bottom-left" | "top-right";

/**
 * Where a part's tooltip goes: the stage corner farthest from the patch's
 * projected centre, among the three not taken by the "Parts active now"
 * panel (bottom right). Top left when the centre is unknown.
 */
export function tipCorner(
  at: { x: number; y: number } | null,
  w: number,
  h: number,
): TipCorner {
  if (!at) return "top-left";
  const corners: [TipCorner, number, number][] = [
    ["top-left", 0, 0],
    ["bottom-left", 0, h],
    ["top-right", w, 0],
  ];
  let best = corners[0]!;
  let far = -1;
  for (const c of corners) {
    const d = Math.hypot(c[1] - at.x, c[2] - at.y);
    if (d > far) {
      far = d;
      best = c;
    }
  }
  return best[0];
}

export type LabelSide = "left" | "right" | "top" | "bottom";

export interface PlacedLabel {
  layer: number;
  /** Anchor in CSS px: the outline point the label sits beside. */
  x: number;
  y: number;
  /** Which side of the anchor the label's box lies on. */
  side: LabelSide;
}

/** The label's box (top-left corner) in CSS px. */
export function labelBox(
  p: PlacedLabel,
  box: LabelBoxSize = LABEL_BOX,
): { x0: number; y0: number } {
  const { w, h, gap } = box;
  switch (p.side) {
    case "left":
      return { x0: p.x - gap - w, y0: p.y - h / 2 };
    case "right":
      return { x0: p.x + gap, y0: p.y - h / 2 };
    case "top":
      return { x0: p.x - w / 2, y0: p.y - gap - h };
    case "bottom":
      return { x0: p.x - w / 2, y0: p.y + gap };
  }
}

/** Projects xyz triples to CSS px; points at or behind the near plane are dropped. */
function projectAllXY(
  m: Float32Array,
  xyz: ArrayLike<number>,
  w: number,
  h: number,
): Float32Array {
  const out = new Float32Array((xyz.length / 3) * 2).fill(NaN);
  for (let k = 0, o = 0; k < xyz.length; k += 3, o += 2) {
    const x = xyz[k]!;
    const y = xyz[k + 1]!;
    const z = xyz[k + 2]!;
    const cw = m[3]! * x + m[7]! * y + m[11]! * z + m[15]!;
    if (!(cw > NEAR)) continue;
    out[o] = ((m[0]! * x + m[4]! * y + m[8]! * z + m[12]!) / cw + 1) * (w / 2);
    out[o + 1] =
      (1 - (m[1]! * x + m[5]! * y + m[9]! * z + m[13]!) / cw) * (h / 2);
  }
  return out;
}

/** The projected centre (mean) of some world points, or null. */
function centreOf(
  m: Float32Array,
  pts: readonly Vec3[],
  w: number,
  h: number,
): { x: number; y: number } | null {
  const s = projectAllXY(m, pts.flat(), w, h);
  let sx = 0;
  let sy = 0;
  let n = 0;
  for (let i = 0; i < s.length; i += 2) {
    if (Number.isNaN(s[i]!)) continue;
    sx += s[i]!;
    sy += s[i + 1]!;
    n++;
  }
  return n > 0 ? { x: sx / n, y: sy / n } : null;
}

/** Margin in px added to a label's span when looking for the outline. */
const SPAN_PAD = 4;

/**
 * Outline anchor for a label on `side` at screen coordinate `c` (x for
 * top/bottom, y for left/right): the outermost hull sample whose other
 * coordinate falls within the label's span. Falls back to the whole
 * outline's extreme when no sample is in the span.
 */
function outlineAnchor(
  hull: Float32Array,
  side: LabelSide,
  c: number,
  box: LabelBoxSize,
): { x: number; y: number } | null {
  const vertical = side === "top" || side === "bottom";
  const half = (vertical ? box.w : box.h) / 2 + SPAN_PAD;
  // Along: the coordinate the label is pushed out on; across: its span.
  const along = vertical ? 1 : 0;
  const across = vertical ? 0 : 1;
  const sign = side === "top" || side === "left" ? -1 : 1;
  let inSpan = -Infinity;
  let any = -Infinity;
  for (let i = 0; i < hull.length; i += 2) {
    const a = hull[i + along]!;
    if (Number.isNaN(a)) continue;
    const v = sign * a;
    if (v > any) any = v;
    if (Math.abs(hull[i + across]! - c) <= half && v > inSpan) inSpan = v;
  }
  const best = inSpan > -Infinity ? inSpan : any;
  if (best === -Infinity) return null;
  const pushed = sign * best;
  return vertical ? { x: c, y: pushed } : { x: pushed, y: c };
}

function onCanvas(
  p: PlacedLabel,
  w: number,
  h: number,
  box: LabelBoxSize,
): boolean {
  const b = labelBox(p, box);
  return b.x0 >= 0 && b.y0 >= 0 && b.x0 + box.w <= w && b.y0 + box.h <= h;
}

/**
 * Places at most one label per layer (or part, with `opts.samples`). `m` is
 * the camera's viewProj; `has` says whether a layer has points. Returns one
 * entry per layer, null when that layer's label is hidden.
 */
export function placeLabels(
  m: Float32Array,
  layers: number,
  w: number,
  h: number,
  has: (layer: number) => boolean,
  opts: PlaceOpts = {},
): (PlacedLabel | null)[] {
  const box = opts.box ?? LABEL_BOX;
  const avoid = opts.avoid ?? [];
  const blocked = (b: { x0: number; y0: number }) =>
    avoid.some(
      (r) =>
        b.x0 < r.x1 &&
        b.x0 + box.w > r.x0 &&
        b.y0 < r.y1 &&
        b.y0 + box.h > r.y0,
    );
  const samples = opts.samples ?? ((l: number) => labelAnchors(l, layers));
  const centres = Array.from({ length: layers }, (_, l) =>
    has(l) ? centreOf(m, samples(l), w, h) : null,
  );
  // Bands spread across the screen: labels above and below; else beside.
  let x0 = Infinity;
  let x1 = -Infinity;
  let y0 = Infinity;
  let y1 = -Infinity;
  for (const c of centres) {
    if (!c) continue;
    x0 = Math.min(x0, c.x);
    x1 = Math.max(x1, c.x);
    y0 = Math.min(y0, c.y);
    y1 = Math.max(y1, c.y);
  }
  const across = x1 - x0 >= y1 - y0;
  const sides: [LabelSide, LabelSide] = across
    ? ["top", "bottom"]
    : ["left", "right"];
  const hull = projectAllXY(m, hullSamples(), w, h);
  const anchors = new Map<string, { x: number; y: number } | null>();
  const anchorFor = (l: number, side: LabelSide) => {
    const key = `${l}:${side}`;
    if (!anchors.has(key)) {
      const c = centres[l]!;
      anchors.set(key, outlineAnchor(hull, side, across ? c.x : c.y, box));
    }
    return anchors.get(key)!;
  };

  const tryStride = (k: number): (PlacedLabel | null)[] | null => {
    const out: (PlacedLabel | null)[] = Array.from(
      { length: layers },
      () => null,
    );
    const placed: { x0: number; y0: number }[] = [];
    let n = 0;
    for (let l = 0; l < layers; l += k) {
      if (!centres[l]) continue;
      const side = sides[n % 2]!;
      n++;
      const a = anchorFor(l, side);
      if (!a) continue;
      const p: PlacedLabel = { layer: l, x: a.x, y: a.y, side };
      if (!onCanvas(p, w, h, box)) continue;
      const b = labelBox(p, box);
      if (blocked(b)) continue;
      if (
        placed.some(
          (q) => Math.abs(q.x0 - b.x0) < box.w && Math.abs(q.y0 - b.y0) < box.h,
        )
      )
        return null;
      placed.push(b);
      out[l] = p;
    }
    return out;
  };
  for (let k = 1; k <= Math.max(1, layers); k++) {
    const out = tryStride(k);
    if (out) return out;
  }
  return Array.from({ length: layers }, () => null);
}
