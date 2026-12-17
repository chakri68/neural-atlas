/**
 * Block label placement for the brain view.
 *
 * Each label is anchored on the cloud's projected side silhouette: the rim
 * point of its slab's cross-section with the smallest (left) or largest
 * (right) screen x. Shown labels alternate left and right. When labels
 * would overlap, an even spread wins over greedy order: the smallest stride
 * k is chosen such that blocks 0, k, 2k, … all fit without overlapping.
 */

import { NEAR } from "./camera";
import { BRAIN, slabZ } from "./geometry";

/** Label box in CSS px, and the gap between the anchor and the box. */
export const LABEL_BOX = { w: 76, h: 24, gap: 6 } as const;

const RIM_SAMPLES = 48;

export interface PlacedLabel {
  layer: number;
  /** Anchor in CSS px: the rim point the label sits beside. */
  x: number;
  y: number;
  /** The label's box lies left of the anchor, or right of it. */
  side: "left" | "right";
}

interface Rim {
  left: { x: number; y: number } | null;
  right: { x: number; y: number } | null;
}

function rim(
  m: Float32Array,
  layer: number,
  layers: number,
  w: number,
  h: number,
): Rim {
  const z = slabZ(layer, layers);
  const s = Math.sqrt(Math.max(0, 1 - (z / BRAIN.rz) ** 2));
  let left: Rim["left"] = null;
  let right: Rim["right"] = null;
  for (let k = 0; k < RIM_SAMPLES; k++) {
    const a = (k / RIM_SAMPLES) * Math.PI * 2;
    const x = Math.cos(a) * BRAIN.rx * s;
    const y = Math.sin(a) * BRAIN.ry * s;
    const cw = m[3]! * x + m[7]! * y + m[11]! * z + m[15]!;
    if (!(cw > NEAR)) continue;
    const p = {
      x: ((m[0]! * x + m[4]! * y + m[8]! * z + m[12]!) / cw + 1) * (w / 2),
      y: (1 - (m[1]! * x + m[5]! * y + m[9]! * z + m[13]!) / cw) * (h / 2),
    };
    if (!left || p.x < left.x) left = p;
    if (!right || p.x > right.x) right = p;
  }
  return { left, right };
}

function boxOf(p: PlacedLabel): { x0: number; y0: number } {
  return {
    x0:
      p.side === "left"
        ? p.x - LABEL_BOX.gap - LABEL_BOX.w
        : p.x + LABEL_BOX.gap,
    y0: p.y - LABEL_BOX.h / 2,
  };
}

function onCanvas(p: PlacedLabel, w: number, h: number): boolean {
  const b = boxOf(p);
  return (
    b.x0 >= 0 && b.y0 >= 0 && b.x0 + LABEL_BOX.w <= w && b.y0 + LABEL_BOX.h <= h
  );
}

/**
 * Places at most one label per layer. `m` is the camera's viewProj; `has`
 * says whether a layer has points. Returns one entry per layer, null when
 * that layer's label is hidden.
 */
export function placeLabels(
  m: Float32Array,
  layers: number,
  w: number,
  h: number,
  has: (layer: number) => boolean,
): (PlacedLabel | null)[] {
  const rims = Array.from({ length: layers }, (_, l) =>
    has(l) ? rim(m, l, layers, w, h) : null,
  );
  const tryStride = (k: number): (PlacedLabel | null)[] | null => {
    const out: (PlacedLabel | null)[] = Array.from(
      { length: layers },
      () => null,
    );
    const placed: { x0: number; y0: number }[] = [];
    let n = 0;
    for (let l = 0; l < layers; l += k) {
      const r = rims[l];
      if (!r) continue;
      const side = n % 2 === 0 ? "left" : "right";
      n++;
      const a = side === "left" ? r.left : r.right;
      if (!a) continue;
      const p: PlacedLabel = { layer: l, x: a.x, y: a.y, side };
      if (!onCanvas(p, w, h)) continue;
      const b = boxOf(p);
      if (
        placed.some(
          (q) =>
            Math.abs(q.x0 - b.x0) < LABEL_BOX.w &&
            Math.abs(q.y0 - b.y0) < LABEL_BOX.h,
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
