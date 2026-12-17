/**
 * Brain geometry: where each neuron point sits in the illustrative 3D cloud.
 *
 * Right-handed, y up. z is front to back: block 0 sits at −rz·0.85 and the
 * last block at +rz·0.85. Each layer is a sheet: an ellipse cross-section of
 * the envelope at its slab, with a slight bulge toward +z at the centre.
 */

export const BRAIN = { rx: 1.0, ry: 0.75, rz: 1.35 } as const;

const SLAB_SPAN = 0.85;
const BULGE = 0.08;
const JITTER = 0.02;
// R2 low-discrepancy sequence constants (from the plastic number).
const PLASTIC = 1.324717957244746;
const R2_A1 = 1 / PLASTIC;
const R2_A2 = 1 / (PLASTIC * PLASTIC);

export function slabZ(layer: number, layers: number): number {
  if (layers <= 1) return 0;
  const f = layer / (layers - 1);
  return (f * 2 - 1) * BRAIN.rz * SLAB_SPAN;
}

/**
 * Maps disc coordinates (u, v) of a layer's sheet into the envelope.
 * `jitter` is in [−1, 1] and moves the point by up to ±0.02 along z.
 */
export function sheetPoint(
  layer: number,
  layers: number,
  u: number,
  v: number,
  jitter: number,
): [number, number, number] {
  // Clamp (u, v) to the unit disc so every point stays in its cross-section.
  let r2 = u * u + v * v;
  if (r2 > 1) {
    const r = Math.sqrt(r2);
    u /= r;
    v /= r;
    r2 = 1;
  }
  const z0 = slabZ(layer, layers);
  const s = Math.sqrt(Math.max(0, 1 - (z0 / BRAIN.rz) ** 2));
  return [
    u * BRAIN.rx * s,
    v * BRAIN.ry * s,
    z0 + BULGE * (1 - r2) + JITTER * jitter,
  ];
}

/** 32-bit integer hash (lowbias32) of a layer/index pair. */
function hash(layer: number, index: number): number {
  let h = (Math.imul(layer + 1, 0x9e3779b1) ^ index) >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x7feb352d);
  h ^= h >>> 15;
  h = Math.imul(h, 0x846ca68b);
  h ^= h >>> 16;
  return h >>> 0;
}

/**
 * Deterministic placeholder spot inside the unit disc. Index i takes the
 * i-th point (s, t) of the R2 low-discrepancy sequence, shifted by a
 * per-layer hash offset, and maps it area-uniformly: r = √s, θ = 2πt.
 * Radius and angle are independent, so the disc fills evenly with no arcs.
 */
export function placeholderUV(layer: number, index: number): [number, number] {
  const os = hash(layer, 0x5eed) / 4294967296;
  const ot = hash(layer, 0x7a11) / 4294967296;
  const s = (os + (index + 1) * R2_A1) % 1;
  const t = (ot + (index + 1) * R2_A2) % 1;
  const r = Math.sqrt(s);
  const a = t * Math.PI * 2;
  return [r * Math.cos(a), r * Math.sin(a)];
}

/**
 * Point positions (x, y, z per point), layer by layer then by neuron index.
 * A null width contributes no points; a null layout uses the placeholder.
 */
export function buildPositions(
  widths: (number | null)[],
  layouts: (Float32Array | null)[],
): Float32Array {
  const layers = widths.length;
  let total = 0;
  for (const w of widths) total += w ?? 0;
  const out = new Float32Array(total * 3);
  let o = 0;
  for (let l = 0; l < layers; l++) {
    const width = widths[l] ?? 0;
    const layout = layouts[l] ?? null;
    const usable = layout !== null && layout.length >= width * 2;
    for (let i = 0; i < width; i++) {
      let u: number;
      let v: number;
      if (usable) {
        u = layout[i * 2]!;
        v = layout[i * 2 + 1]!;
        if (!Number.isFinite(u) || !Number.isFinite(v)) [u, v] = [0, 0];
      } else {
        [u, v] = placeholderUV(l, i);
      }
      const jitter = (hash(l, i) / 4294967296) * 2 - 1;
      const p = sheetPoint(l, layers, u, v, jitter);
      out[o++] = p[0];
      out[o++] = p[1];
      out[o++] = p[2];
    }
  }
  return out;
}
