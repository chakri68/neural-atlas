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
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
const GOLDEN_FRAC = (Math.sqrt(5) - 1) / 2;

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
  const z0 = slabZ(layer, layers);
  const s = Math.sqrt(Math.max(0, 1 - (z0 / BRAIN.rz) ** 2));
  const r2 = Math.min(1, u * u + v * v);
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
 * Deterministic placeholder spot inside the unit disc: a golden-angle spiral
 * by index, rotated and phase-shifted per layer so adjacent sheets differ.
 */
export function placeholderUV(layer: number, index: number): [number, number] {
  const phase = hash(layer, 0) / 4294967296;
  const f = ((index + 0.5) * GOLDEN_FRAC + phase) % 1;
  const r = Math.sqrt(f);
  const a = index * GOLDEN_ANGLE + phase * Math.PI * 2;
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
