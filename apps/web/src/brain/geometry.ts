/**
 * Brain geometry: where each neuron point sits in the illustrative 3D brain.
 *
 * Right-handed, y up, z front (−) to back (+). The shape is decoration: two
 * parts, a cerebrum and a cerebellum tucked under its back, each a pair of
 * hemispheres split by a midline gap. Neurons sit on a thin shell just inside
 * each part's surface.
 *
 * Block l of L takes a band of its part along the front→back axis: block 0 at
 * the front of the cerebrum, the last `cerebellumBlocks(L)` blocks on the
 * cerebellum. Grooves separate neighbouring bands. Within a band, a layer's
 * disc coordinates (u, v) go through the inverse concentric map to a square
 * (a, b): `a` wraps around the coronal cross-section, from the left
 * hemisphere's lower edge over the top to the right one's, and `b` runs along
 * the band. Disc neighbours stay neighbours on the band.
 */

type Vec3 = [number, number, number];
export type Part = "cerebrum" | "cerebellum";

export interface PartShape {
  /** Centre of the part; each hemisphere sits HEMI_GAP to its side of it. */
  centre: Vec3;
  /** Ellipsoid half-axes of one part before deformation. */
  rx: number;
  ry: number;
  rz: number;
}

export const PARTS: Readonly<Record<Part, PartShape>> = {
  cerebrum: { centre: [0, 0.12, -0.08], rx: 0.95, ry: 0.75, rz: 1.35 },
  cerebellum: { centre: [0, -0.42, 0.82], rx: 0.62, ry: 0.3, rz: 0.45 },
};

/** Each hemisphere is offset this far from the midline in x. */
export const HEMI_GAP = 0.05;
/** Points lie 0–SHELL of their radial distance from the band axis inside the surface. */
export const SHELL = 0.06;
/** Share of a band's slot left empty on each side facing a neighbour. */
export const GROOVE = 0.15;
/** Groove waviness: band shift along its axis, as a share of the band's slot. */
export const WAVE = 0.08;
const CEREBELLUM_SHARE = 0.12;

/** How far round the cross-section `a` wraps, from the top (0) toward the bottom (π). */
const WRAP = Math.PI * 0.9;
/** Front→back angle at the part's ends (t = ±1); short of the pole so ends don't crowd. */
const BETA_MAX = Math.PI * 0.47;
/** Blend of z-even (1) and angle-even (0) band spacing; z-even keeps end grooves wide. */
const Z_EVEN = 0.5;
/** Cerebrum base: flattened below y = −FLAT·ry (local), with a soft corner. */
const FLAT = 0.4;
/** Extra depth of the base plane in the middle third, so the underside sags there. */
const SAG = 0.2;
const FLAT_SOFT = 0.6;
/** Temporal lobes: bulge at the lower sides, middle third, a little forward. */
const TEMPORAL = { amp: 0.28, e: [0.85, -0.72, -0.05] as Vec3, width: 0.36 };
/** The hemispheres dip toward the midline fissure. */
const FISSURE = { depth: 0.07, width: 0.16 };
/** Front taper: the frontal lobe is narrower and lower than the back. */
const TAPER = 0.15;
/** Fold displacement along the radial direction, in world units. */
const FOLD_AMP = 0.03;

// R2 low-discrepancy sequence constants (from the plastic number).
const PLASTIC = 1.324717957244746;
const R2_A1 = 1 / PLASTIC;
const R2_A2 = 1 / (PLASTIC * PLASTIC);

/** Number of blocks on the cerebellum: max(1, round(L·0.12)) when L ≥ 2, else 0. */
export function cerebellumBlocks(layers: number): number {
  return layers >= 2 ? Math.max(1, Math.round(layers * CEREBELLUM_SHARE)) : 0;
}

export interface Band {
  part: Part;
  /** Extent along the part's front→back axis t ∈ [−1, 1], grooves removed. */
  z0: number;
  z1: number;
}

/**
 * The band of block `layer`. Each part is split into equal slots; a slot
 * gives up GROOVE of its length on each side that faces another band. The
 * part's two ends keep theirs, so one band covers its whole part.
 */
export function bandOf(layer: number, layers: number): Band {
  const C = cerebellumBlocks(layers);
  const N = Math.max(1, layers - C);
  const onCerebrum = layer < N;
  const n = onCerebrum ? N : Math.max(1, C);
  const k = Math.min(n - 1, Math.max(0, onCerebrum ? layer : layer - N));
  const slot = 2 / n;
  const s0 = -1 + k * slot;
  return {
    part: onCerebrum ? "cerebrum" : "cerebellum",
    z0: s0 + (k > 0 ? GROOVE * slot : 0),
    z1: s0 + slot - (k < n - 1 ? GROOVE * slot : 0),
  };
}

/**
 * Inverse Shirley–Chiu concentric map, disc → square. Exactly inverts the
 * forward map in `layoutMath.rankToDisc`: for |a| > |b|, r = a and
 * φ = π/4·b/a; otherwise r = b and φ = π/2 − π/4·a/b.
 */
export function concentricSquare(u: number, v: number): [number, number] {
  const r = Math.hypot(u, v);
  if (r === 0) return [0, 0];
  if (u * u > v * v) {
    // Forward branch with r = a: (u, v) = a·(cos φ, sin φ), |φ| < π/4.
    const a = u > 0 ? r : -r;
    const phi = Math.atan2(v / a, u / a);
    return [a, (a * phi) / (Math.PI / 4)];
  }
  const b = v > 0 ? r : -r;
  const phi = Math.atan2(v / b, u / b);
  return [((Math.PI / 2 - phi) * b) / (Math.PI / 4), b];
}

const smoothstep = (e0: number, e1: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
};

/** Polynomial smooth minimum. */
function smin(a: number, b: number, k: number): number {
  const h = Math.min(1, Math.max(0, 0.5 + (0.5 * (b - a)) / k));
  return b + (a - b) * h - k * h * (1 - h);
}

/** Deterministic sum of sines in [−1, 1] over the unit direction e (|ex| so both sides match). */
function folds(part: Part, ex: number, ey: number, ez: number): number {
  const x = Math.abs(ex);
  if (part === "cerebellum") {
    // Folia: fine ridges running across the part.
    return 0.7 * Math.sin(22 * ey + 3 * ez) + 0.3 * Math.sin(9 * x + 15 * ez);
  }
  return (
    0.45 * Math.sin(11.3 * ez + 6.1 * ey + 1.3) +
    0.35 * Math.sin(9.7 * x - 7.9 * ez + 0.4) +
    0.2 * Math.sin(14.9 * ey - 12.1 * x + 2.2)
  );
}

/**
 * Distance from a hemisphere's centre to the part's surface along the unit
 * direction (dx, dy, dz), in that hemisphere's local frame (x pointing away
 * from the midline is positive on the right, negative on the left).
 */
export function surfaceRadius(
  part: Part,
  dx: number,
  dy: number,
  dz: number,
): number {
  const { rx, ry, rz } = PARTS[part];
  // Where the ray meets the base ellipsoid, and that point on the unit sphere.
  const r0 = 1 / Math.hypot(dx / rx, dy / ry, dz / rz);
  const ex = (dx * r0) / rx;
  const ey = (dy * r0) / ry;
  const ez = (dz * r0) / rz;
  let g = 1;
  if (part === "cerebrum") {
    // Narrower, lower frontal lobe.
    g *= 1 - TAPER * smoothstep(0.2, 1, -ez) * (1 - Math.abs(ez) * 0.5);
    // Dip toward the midline fissure.
    g *= 1 - FISSURE.depth * Math.exp(-((ex / FISSURE.width) ** 2));
    // Flatten the base: the ray hits the plane y = −FLAT·ry at scale yPlane.
    const yDown = -dy * r0 * g;
    const plane = (FLAT + SAG * (1 - ez * ez) ** 2) * ry;
    if (yDown > 0) g = smin(g, (g * plane) / yDown, FLAT_SOFT);
    // Temporal lobes hang at the lower sides of the middle third.
    const [tx, ty, tz] = TEMPORAL.e;
    const d2 = (Math.abs(ex) - tx) ** 2 + (ey - ty) ** 2 + (ez - tz) ** 2;
    g += TEMPORAL.amp * Math.exp(-d2 / TEMPORAL.width ** 2);
  }
  return r0 * g + FOLD_AMP * folds(part, ex, ey, ez);
}

/**
 * A point on a part from square coordinates: a ∈ [−1, 1] around, t ∈ [−1, 1]
 * front→back. The surface point is where the ray from the hemisphere's
 * centre meets the surface; `depth01` then moves it inward along the radial
 * direction from the band axis (perpendicular to z), so depth never blurs the
 * grooves between bands.
 */
function partPoint(
  part: Part,
  a: number,
  t: number,
  depth01: number,
  out: Vec3 = [0, 0, 0],
): Vec3 {
  const shape = PARTS[part];
  const side = a < 0 ? -1 : 1;
  const alpha = Math.abs(a) * WRAP;
  const tc = Math.max(-1, Math.min(1, t));
  const beta =
    Z_EVEN * Math.asin(tc * Math.sin(BETA_MAX)) + (1 - Z_EVEN) * tc * BETA_MAX;
  const cb = Math.cos(beta);
  // Unit-sphere direction, then the matching ray from the hemisphere's centre.
  let dx = side * Math.sin(alpha) * cb * shape.rx;
  let dy = Math.cos(alpha) * cb * shape.ry;
  let dz = Math.sin(beta) * shape.rz;
  const len = Math.hypot(dx, dy, dz);
  dx /= len;
  dy /= len;
  dz /= len;
  const R = surfaceRadius(part, dx, dy, dz);
  const k = 1 - SHELL * Math.min(1, Math.max(0, depth01));
  const [cx, cy, cz] = shape.centre;
  out[0] = cx + side * HEMI_GAP + dx * R * k;
  out[1] = cy + dy * R * k;
  out[2] = cz + dz * R;
  return out;
}

/** Axis position of square (a, b) within a band, with the groove's wave. */
function bandT(band: Band, a: number, b: number): number {
  const len = band.z1 - band.z0;
  const t = band.z0 + ((b + 1) / 2) * len;
  const alpha = Math.abs(a) * WRAP;
  return t + WAVE * len * Math.sin(3 * alpha + 0.7);
}

/**
 * Maps disc coordinates (u, v) of block `layer` onto its band. `depth01` in
 * [0, 1] sets how far inside the surface the point sits (0 = on it).
 */
export function bandPoint(
  layer: number,
  layers: number,
  u: number,
  v: number,
  depth01: number,
): Vec3 {
  return bandPointIn(bandOf(layer, layers), u, v, depth01);
}

/**
 * A rectangle of a part's surface in square coordinates: `a` from a0 to a1
 * around the cross-section (−1 left lower edge, 0 top, 1 right lower edge),
 * and `t` from t0 to t1 along the part's front→back axis. A block's band is
 * the rectangle a ∈ [−1, 1], t ∈ [z0, z1]; M9 parts can use smaller ones.
 */
export interface Patch {
  part: Part;
  a0: number;
  a1: number;
  t0: number;
  t1: number;
  /**
   * Amplitude of the groove's wave along t. Default: WAVE of the patch's t
   * length (block bands, all the same length). Patches of different lengths
   * that share a groove need one amplitude, or their edges would cross.
   */
  wave?: number;
}

/**
 * Maps disc coordinates (u, v) onto a patch: the inverse concentric map to
 * the square, then the square stretched over the rectangle, with the
 * groove's wave along t. `depth01` in [0, 1] sets how far inside the surface
 * the point sits. Writes into `out` when given, so hot loops allocate
 * nothing per point. A patch spanning a = 0 is split by the midline.
 */
export function patchPointIn(
  rect: Patch,
  u: number,
  v: number,
  depth01: number,
  out?: Vec3,
): Vec3 {
  const r2 = u * u + v * v;
  if (r2 > 1) {
    const r = Math.sqrt(r2);
    u /= r;
    v /= r;
  }
  const [sa, sb] = concentricSquare(u, v);
  return patchSquarePointIn(rect, sa, sb, depth01, out);
}

/**
 * `patchPointIn` for square coordinates (sa, sb) in [−1, 1]², already past
 * the inverse concentric map: sa runs across the patch's a range, sb along
 * its t range (with the groove's wave).
 */
export function patchSquarePointIn(
  rect: Patch,
  sa: number,
  sb: number,
  depth01: number,
  out?: Vec3,
): Vec3 {
  const a = rect.a0 + ((sa + 1) / 2) * (rect.a1 - rect.a0);
  const len = rect.t1 - rect.t0;
  const amp = rect.wave ?? WAVE * len;
  const t =
    rect.t0 +
    ((sb + 1) / 2) * len +
    amp * Math.sin(3 * Math.abs(a) * WRAP + 0.7);
  return partPoint(rect.part, a, t, depth01, out);
}

/** A point on a part's surface from square coordinates (a around, t along); see `partPoint`. */
export function surfacePoint(
  part: Part,
  a: number,
  t: number,
  depth01 = 0,
  out?: Vec3,
): Vec3 {
  return partPoint(part, a, t, depth01, out);
}

/** `bandPoint` for a band already looked up, so callers can hoist `bandOf`. */
export function bandPointIn(
  band: Band,
  u: number,
  v: number,
  depth01: number,
  out?: Vec3,
): Vec3 {
  return patchPointIn(
    { part: band.part, a0: -1, a1: 1, t0: band.z0, t1: band.z1 },
    u,
    v,
    depth01,
    out,
  );
}

const RIM_SAMPLES = 48;

/** Points around the middle of a band, on the surface, for label anchoring. */
export function labelAnchors(layer: number, layers: number): Vec3[] {
  const band = bandOf(layer, layers);
  const out: Vec3[] = [];
  for (let k = 0; k < RIM_SAMPLES; k++) {
    const a = -1 + (2 * k) / (RIM_SAMPLES - 1);
    out.push(partPoint(band.part, a, bandT(band, a, 0), 0));
  }
  return out;
}

/** Bounds of the whole shape, sampled over both parts' surfaces with a margin. */
function bounds() {
  let rx = 0;
  let ry = 0;
  let rz = 0;
  let radius = 0;
  const n = 96;
  for (const part of ["cerebrum", "cerebellum"] as const) {
    for (let i = 0; i <= n; i++) {
      for (let j = 0; j <= n; j++) {
        const [x, y, z] = partPoint(
          part,
          -1 + (2 * i) / n,
          -1 + (2 * j) / n,
          0,
        );
        rx = Math.max(rx, Math.abs(x));
        ry = Math.max(ry, Math.abs(y));
        rz = Math.max(rz, Math.abs(z));
        radius = Math.max(radius, Math.hypot(x, y, z));
      }
    }
  }
  const m = 1.02;
  return { rx: rx * m, ry: ry * m, rz: rz * m, radius: radius * m };
}

const BOUNDS = bounds();

const HULL_N = 80;
let hull: Float32Array | null = null;

/**
 * Surface samples of both parts (x, y, z per sample), for finding the
 * shape's projected outline. Computed once.
 */
export function hullSamples(): Float32Array {
  if (hull) return hull;
  const out: number[] = [];
  const p: Vec3 = [0, 0, 0];
  for (const part of ["cerebrum", "cerebellum"] as const)
    for (let i = 0; i <= HULL_N; i++)
      for (let j = 0; j <= HULL_N; j++) {
        partPoint(part, -1 + (2 * i) / HULL_N, -1 + (2 * j) / HULL_N, 0, p);
        out.push(p[0], p[1], p[2]);
      }
  hull = new Float32Array(out);
  return hull;
}

/** Half-extents of the shape's bounding box about the origin. */
export const BRAIN: Readonly<{ rx: number; ry: number; rz: number }> = {
  rx: BOUNDS.rx,
  ry: BOUNDS.ry,
  rz: BOUNDS.rz,
};

/** Radius of a sphere about the origin that holds every point. */
export const BOUND_RADIUS = BOUNDS.radius;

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

/** Shell depth in [0, 1) of neuron `index` of block `layer`: a fixed per-point hash. */
export function pointDepth(layer: number, index: number): number {
  return hash(layer, index) / 4294967296;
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
 * A null width contributes no points but keeps its band; a null layout uses
 * the placeholder. Each point's shell depth comes from a per-point hash.
 */
export function buildPositions(
  widths: (number | null)[],
  layouts: (Float32Array | null)[],
): Float32Array {
  const layers = widths.length;
  let total = 0;
  for (const w of widths) total += w ?? 0;
  const out = new Float32Array(total * 3);
  const p: Vec3 = [0, 0, 0];
  let o = 0;
  for (let l = 0; l < layers; l++) {
    const width = widths[l] ?? 0;
    const layout = layouts[l] ?? null;
    const usable = layout !== null && layout.length >= width * 2;
    if (width === 0) continue;
    const band = bandOf(l, layers);
    const rect: Patch = {
      part: band.part,
      a0: -1,
      a1: 1,
      t0: band.z0,
      t1: band.z1,
    };
    for (let i = 0; i < width; i++) {
      let u: number;
      let v: number;
      if (usable) {
        u = layout[i * 2]!;
        v = layout[i * 2 + 1]!;
        if (!Number.isFinite(u) || !Number.isFinite(v)) u = v = 0;
      } else {
        const uv = placeholderUV(l, i);
        u = uv[0];
        v = uv[1];
      }
      const depth01 = hash(l, i) / 4294967296;
      patchPointIn(rect, u, v, depth01, p);
      out[o++] = p[0];
      out[o++] = p[1];
      out[o++] = p[2];
    }
  }
  return out;
}
