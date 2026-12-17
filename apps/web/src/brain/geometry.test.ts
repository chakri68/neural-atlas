import { describe, expect, it } from "vitest";
import {
  BOUND_RADIUS,
  BRAIN,
  HEMI_GAP,
  PARTS,
  SHELL,
  bandOf,
  bandPoint,
  bandPointIn,
  buildPositions,
  patchPointIn,
  cerebellumBlocks,
  concentricSquare,
  labelAnchors,
  placeholderUV,
  surfaceRadius,
} from "./geometry";
import { rankToDisc } from "./layoutMath";

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function discPoint(r: () => number): [number, number] {
  let u = 0;
  let v = 0;
  do {
    u = r() * 2 - 1;
    v = r() * 2 - 1;
  } while (u * u + v * v > 1);
  return [u, v];
}

/** Which hemisphere a point is on, and its direction from that hemisphere's centre. */
function local(
  part: "cerebrum" | "cerebellum",
  p: [number, number, number],
): [number, number, number] {
  const c = PARTS[part].centre;
  const side = p[0] < 0 ? -1 : 1;
  return [p[0] - c[0] - side * HEMI_GAP, p[1] - c[1], p[2] - c[2]];
}

/** Front-to-back angle of a point on its part, from the ellipsoid-normalised direction. */
function axisAngle(
  part: "cerebrum" | "cerebellum",
  p: [number, number, number],
): number {
  const [dx, dy, dz] = local(part, p);
  const { rx, ry, rz } = PARTS[part];
  const ex = dx / rx;
  const ey = dy / ry;
  const ez = dz / rz;
  return Math.asin(ez / Math.hypot(ex, ey, ez));
}

describe("concentricSquare", () => {
  it("inverts rankToDisc's Shirley–Chiu map", () => {
    // Point k has x rank k and y rank (k·m mod n), so its square coordinates are known.
    const n = 401;
    for (const m of [1, 97, 211, 300]) {
      const xy = new Float32Array(2 * n);
      for (let k = 0; k < n; k++) {
        xy[2 * k] = k;
        xy[2 * k + 1] = (k * m) % n;
      }
      const disc = rankToDisc(xy);
      for (let k = 0; k < n; k++) {
        const a = (2 * k) / (n - 1) - 1;
        const b = (2 * ((k * m) % n)) / (n - 1) - 1;
        const [sa, sb] = concentricSquare(disc[2 * k]!, disc[2 * k + 1]!);
        expect(Math.abs(sa - a), `k=${k} m=${m}`).toBeLessThan(1e-6);
        expect(Math.abs(sb - b), `k=${k} m=${m}`).toBeLessThan(1e-6);
      }
    }
  });
  it("maps the centre to the centre and stays in the square", () => {
    expect(concentricSquare(0, 0)).toEqual([0, 0]);
    const r = rng(3);
    for (let i = 0; i < 2000; i++) {
      const [a, b] = concentricSquare(...discPoint(r));
      expect(Math.abs(a)).toBeLessThanOrEqual(1 + 1e-12);
      expect(Math.abs(b)).toBeLessThanOrEqual(1 + 1e-12);
    }
  });
  it("keeps disc neighbours close in the square away from the centre", () => {
    const r = rng(11);
    let n = 0;
    while (n < 2000) {
      const [u, v] = discPoint(r);
      if (u * u + v * v < 0.1 ** 2) continue;
      const ang = r() * Math.PI * 2;
      const d = r() * 0.01;
      const u2 = u + d * Math.cos(ang);
      const v2 = v + d * Math.sin(ang);
      if (u2 * u2 + v2 * v2 > 1) continue;
      const [a1, b1] = concentricSquare(u, v);
      const [a2, b2] = concentricSquare(u2, v2);
      expect(Math.hypot(a1 - a2, b1 - b2)).toBeLessThan(d * 4 + 1e-9);
      n++;
    }
  });
});

describe("bandOf", () => {
  it("gives the last blocks to the cerebellum", () => {
    expect(cerebellumBlocks(1)).toBe(0);
    expect(cerebellumBlocks(2)).toBe(1);
    expect(cerebellumBlocks(3)).toBe(1);
    expect(cerebellumBlocks(26)).toBe(3);
    const parts = Array.from({ length: 26 }, (_, l) => bandOf(l, 26).part);
    expect(parts.slice(0, 23).every((p) => p === "cerebrum")).toBe(true);
    expect(parts.slice(23)).toEqual(["cerebellum", "cerebellum", "cerebellum"]);
  });
  it("orders bands front to back, disjoint, with grooves between them", () => {
    for (const part of ["cerebrum", "cerebellum"] as const) {
      const bands = Array.from({ length: 26 }, (_, l) => bandOf(l, 26)).filter(
        (b) => b.part === part,
      );
      for (const b of bands) {
        expect(b.z1).toBeGreaterThan(b.z0);
        expect(b.z0).toBeGreaterThanOrEqual(-1);
        expect(b.z1).toBeLessThanOrEqual(1);
      }
      for (let i = 1; i < bands.length; i++) {
        const prev = bands[i - 1]!;
        const cur = bands[i]!;
        const gap = cur.z0 - prev.z1;
        expect(gap).toBeGreaterThanOrEqual(0.15 * (prev.z1 - prev.z0) * 2);
        expect(gap).toBeGreaterThanOrEqual(0.15 * (cur.z1 - cur.z0) * 2);
      }
    }
  });
  it("covers the whole cerebrum with one band when there is one block", () => {
    const b = bandOf(0, 1);
    expect(b).toEqual({ part: "cerebrum", z0: -1, z1: 1 });
  });
  it("is valid for two and three blocks", () => {
    for (const L of [2, 3]) {
      for (let l = 0; l < L; l++) {
        const b = bandOf(l, L);
        expect(Number.isFinite(b.z0)).toBe(true);
        expect(Number.isFinite(b.z1)).toBe(true);
        expect(b.z1).toBeGreaterThan(b.z0);
      }
      expect(bandOf(0, L).part).toBe("cerebrum");
      expect(bandOf(L - 1, L).part).toBe("cerebellum");
    }
  });
});

describe("bandPoint", () => {
  it("is deterministic and finite", () => {
    const r = rng(5);
    for (const L of [1, 2, 3, 26]) {
      for (let l = 0; l < L; l++) {
        for (let i = 0; i < 50; i++) {
          const [u, v] = discPoint(r);
          const d = r();
          const p = bandPoint(l, L, u, v, d);
          expect(bandPoint(l, L, u, v, d)).toEqual(p);
          for (const c of p) expect(Number.isFinite(c)).toBe(true);
        }
      }
    }
  });
  it("leaves a midline gap on the cerebrum's upper half", () => {
    const r = rng(9);
    for (let l = 0; l < 23; l++) {
      for (let i = 0; i < 400; i++) {
        const [u, v] = discPoint(r);
        const [x, y] = bandPoint(l, 26, u, v, r());
        if (y > 0) expect(Math.abs(x)).toBeGreaterThanOrEqual(0.04);
      }
    }
  });
  it("puts every point within the shell, 0–6% inside the surface", () => {
    const r = rng(13);
    for (let l = 0; l < 26; l++) {
      const part = bandOf(l, 26).part;
      for (let i = 0; i < 200; i++) {
        const [u, v] = discPoint(r);
        const p = bandPoint(l, 26, u, v, r());
        // The surface point for the same neuron is on the surface...
        const s = bandPoint(l, 26, u, v, 0);
        const d = local(part, s);
        const len = Math.hypot(...d);
        const R = surfaceRadius(part, d[0] / len, d[1] / len, d[2] / len);
        expect(len / R).toBeCloseTo(1, 9);
        // ...and the point sits 0–6% inward of it, radially from the band axis.
        expect(p[2]).toBe(s[2]);
        const c = PARTS[part].centre;
        const side = s[0] < 0 ? -1 : 1;
        const ax = c[0] + side * HEMI_GAP;
        const rp = Math.hypot(p[0] - ax, p[1] - c[1]);
        const rs = Math.hypot(s[0] - ax, s[1] - c[1]);
        const cross = (p[0] - ax) * (s[1] - c[1]) - (p[1] - c[1]) * (s[0] - ax);
        expect(Math.abs(cross)).toBeLessThan(1e-9);
        expect(rp / rs).toBeLessThanOrEqual(1 + 1e-9);
        expect(rp / rs).toBeGreaterThanOrEqual(1 - SHELL - 1e-9);
      }
    }
    expect(SHELL).toBe(0.06);
  });
  it("never interleaves neighbouring bands along the band axis", () => {
    const r = rng(17);
    const range = (l: number) => {
      const part = bandOf(l, 26).part;
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = 0; i < 600; i++) {
        const [u, v] = discPoint(r);
        const t = axisAngle(part, bandPoint(l, 26, u, v, 0));
        lo = Math.min(lo, t);
        hi = Math.max(hi, t);
      }
      return { part, lo, hi };
    };
    const ranges = Array.from({ length: 26 }, (_, l) => range(l));
    for (let l = 1; l < 26; l++) {
      if (ranges[l]!.part !== ranges[l - 1]!.part) continue;
      expect(ranges[l]!.lo, `band ${l}`).toBeGreaterThan(ranges[l - 1]!.hi);
    }
  });
  it("keeps block 0 at the front and the cerebellum under the back", () => {
    const front = bandPoint(0, 26, 0, 0, 0);
    const back = bandPoint(22, 26, 0, 0, 0);
    expect(front[2]).toBeLessThan(back[2]);
    expect(PARTS.cerebellum.centre[2]).toBeGreaterThan(0);
    expect(PARTS.cerebellum.centre[1]).toBeLessThan(PARTS.cerebrum.centre[1]);
  });
  it("keeps disc neighbours close in 3D within a band", () => {
    const r = rng(21);
    for (const l of [0, 5, 12, 22, 24]) {
      let n = 0;
      while (n < 200) {
        const [u, v] = discPoint(r);
        if (u * u + v * v < 0.05 ** 2) continue;
        // |u| < 0.03 straddles the intended midline split (tested below).
        if (Math.abs(u) < 0.03) continue;
        const ang = r() * Math.PI * 2;
        const d = r() * 0.02;
        const u2 = u + d * Math.cos(ang);
        const v2 = v + d * Math.sin(ang);
        if (u2 * u2 + v2 * v2 > 1) continue;
        const p = bandPoint(l, 26, u, v, 0.5);
        const q = bandPoint(l, 26, u2, v2, 0.5);
        expect(
          Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]),
          `layer ${l} (${u}, ${v})`,
        ).toBeLessThan(0.08);
        n++;
      }
    }
  });
  it("jumps across the midline only where u changes sign", () => {
    for (const l of [0, 5, 12, 22, 24]) {
      for (const v of [0.3, 0.6, 0.9]) {
        const left = bandPoint(l, 26, -0.005, v, 0);
        const right = bandPoint(l, 26, 0.005, v, 0);
        expect(left[0], `layer ${l} v ${v}`).toBeLessThan(0);
        expect(right[0], `layer ${l} v ${v}`).toBeGreaterThan(0);
        // The two hemispheres' offsets make the split at least 2·HEMI_GAP wide.
        expect(right[0] - left[0]).toBeGreaterThanOrEqual(2 * HEMI_GAP * 0.95);
      }
    }
  });
  it("builds 26 × 6912 positions quickly", () => {
    const widths = Array<number>(26).fill(6912);
    const layouts = widths.map(() => null);
    buildPositions(widths, layouts);
    const t0 = performance.now();
    const out = buildPositions(widths, layouts);
    const ms = performance.now() - t0;
    console.info(`buildPositions 26 × 6912: ${ms.toFixed(1)} ms`);
    expect(out.length).toBe(26 * 6912 * 3);
  });
  it("bandPointIn is patchPointIn over the band's full rectangle", () => {
    const r = rng(5);
    for (const l of [0, 13, 24]) {
      const band = bandOf(l, 26);
      const rect = { part: band.part, a0: -1, a1: 1, t0: band.z0, t1: band.z1 };
      for (let k = 0; k < 50; k++) {
        const [u, v] = discPoint(r);
        const d = r();
        const a = bandPointIn(band, u, v, d);
        const out: [number, number, number] = [0, 0, 0];
        const b = patchPointIn(rect, u, v, d, out);
        expect(b).toBe(out);
        for (let i = 0; i < 3; i++) expect(a[i]).toBeCloseTo(b[i]!, 9);
      }
    }
  });
  it("patchPointIn keeps a sub-rectangle inside its slice of the band", () => {
    const band = bandOf(4, 26);
    const half = {
      part: band.part,
      a0: 0.2,
      a1: 0.8,
      t0: band.z0,
      t1: band.z1,
    };
    const r = rng(9);
    for (let k = 0; k < 100; k++) {
      const [u, v] = discPoint(r);
      const p = patchPointIn(half, u, v, 0);
      // a in [0.2, 0.8] lies on the right hemisphere.
      expect(p[0]).toBeGreaterThan(0);
    }
  });
  it("clamps (u, v) to the unit disc", () => {
    const a = bandPoint(3, 26, 3, 4, 0.2);
    const b = bandPoint(3, 26, 0.6, 0.8, 0.2);
    for (let k = 0; k < 3; k++) expect(a[k]).toBeCloseTo(b[k]!, 6);
  });
});

describe("labelAnchors", () => {
  it("samples the band's rim on its own part", () => {
    for (const l of [0, 10, 24]) {
      const pts = labelAnchors(l, 26);
      expect(pts.length).toBeGreaterThan(8);
      const part = bandOf(l, 26).part;
      for (const p of pts) {
        const d = local(part, p);
        const len = Math.hypot(...d);
        const R = surfaceRadius(part, d[0] / len, d[1] / len, d[2] / len);
        expect(len / R).toBeCloseTo(1, 6);
      }
    }
  });
});

describe("placeholderUV", () => {
  it("is deterministic, inside the disc and distinct", () => {
    const seen = new Set<string>();
    for (let i = 0; i < 1000; i++) {
      const [u, v] = placeholderUV(2, i);
      expect(placeholderUV(2, i)).toEqual([u, v]);
      expect(u * u + v * v).toBeLessThanOrEqual(1);
      seen.add(`${u.toFixed(6)},${v.toFixed(6)}`);
    }
    expect(seen.size).toBe(1000);
  });
});

describe("buildPositions", () => {
  it("orders points layer by layer and falls back to placeholders", () => {
    const layout0 = new Float32Array([0.5, 0, -0.5, 0, 0, 0.5]);
    const pos = buildPositions([3, null, 2], [layout0, null, null]);
    expect(pos).toHaveLength(3 * 5);
    // Layer 0, point 0 has u > 0: the right hemisphere. Point 1 has u < 0: the left.
    expect(pos[0]!).toBeGreaterThan(0);
    expect(pos[3]!).toBeLessThan(0);
    // Layer 2 is the cerebellum, under the back.
    const [u, v] = placeholderUV(2, 0);
    const want = bandPoint(2, 3, u, v, 0);
    expect(Math.abs(pos[9]! - want[0])).toBeLessThan(0.1);
    expect(Math.abs(pos[10]! - want[1])).toBeLessThan(0.1);
    expect(Math.abs(pos[11]! - want[2])).toBeLessThan(0.1);
  });
  it("keeps every block's slot when a width is null", () => {
    const widths = Array.from({ length: 26 }, () => 40);
    const a = buildPositions(widths, Array(26).fill(null));
    const nulled = widths.slice() as (number | null)[];
    nulled[4] = null;
    const b = buildPositions(nulled, Array(26).fill(null));
    // Layer 5's points come straight after layer 3's in b, and after layer 4's in a.
    const a5 = Array.from(a.subarray(5 * 40 * 3, 6 * 40 * 3));
    const b5 = Array.from(b.subarray(4 * 40 * 3, 5 * 40 * 3));
    expect(b5).toEqual(a5);
  });
  it("is deterministic, finite and inside the bounds", () => {
    const widths = [100, 50, 80, null, 120];
    const a = buildPositions(widths, Array(5).fill(null));
    const b = buildPositions(widths, Array(5).fill(null));
    expect(Array.from(a)).toEqual(Array.from(b));
    const big = buildPositions(
      Array.from({ length: 26 }, () => 500),
      Array(26).fill(null),
    );
    for (let i = 0; i < big.length; i += 3) {
      const [x, y, z] = [big[i]!, big[i + 1]!, big[i + 2]!];
      expect(Number.isFinite(x + y + z)).toBe(true);
      expect(Math.abs(x)).toBeLessThanOrEqual(BRAIN.rx);
      expect(Math.abs(y)).toBeLessThanOrEqual(BRAIN.ry);
      expect(Math.abs(z)).toBeLessThanOrEqual(BRAIN.rz);
      expect(Math.hypot(x, y, z)).toBeLessThanOrEqual(BOUND_RADIUS);
    }
  });
  it("clamps out-of-disc layout coords", () => {
    const far = buildPositions([1], [new Float32Array([3, 4])]);
    const unit = buildPositions([1], [new Float32Array([0.6, 0.8])]);
    for (let k = 0; k < 3; k++) expect(far[k]).toBeCloseTo(unit[k]!, 6);
  });
});

describe("placeholderUV coverage", () => {
  const N = 1000;
  for (const layer of [0, 2, 17]) {
    it(`fills the disc evenly for layer ${layer}`, () => {
      const pts = Array.from({ length: N }, (_, i) => placeholderUV(layer, i));
      // Equal-area radial rings (r² in quarters / eighths).
      const ring = (r2: number, k: number) =>
        Math.min(k - 1, Math.floor(r2 * k));
      const ang = (u: number, v: number) =>
        (((Math.atan2(v, u) / (2 * Math.PI)) % 1) + 1) % 1;
      // Each of 4 radius bands spans at least 300 degrees of angle.
      for (let b = 0; b < 4; b++) {
        const a = pts
          .filter(([u, v]) => ring(u * u + v * v, 4) === b)
          .map(([u, v]) => ang(u, v) * 360)
          .sort((x, y) => x - y);
        expect(a.length).toBeGreaterThan(100);
        let gap = 360 - a[a.length - 1]! + a[0]!;
        for (let i = 1; i < a.length; i++)
          gap = Math.max(gap, a[i]! - a[i - 1]!);
        expect(360 - gap).toBeGreaterThanOrEqual(300);
      }
      // 8x8 angular-radial histogram: no empty cell beyond the innermost ring.
      const hist = new Array(64).fill(0);
      for (const [u, v] of pts) {
        const r = ring(u * u + v * v, 8);
        const t = Math.min(7, Math.floor(ang(u, v) * 8));
        hist[r * 8 + t]++;
      }
      for (let r = 1; r < 8; r++)
        for (let t = 0; t < 8; t++) expect(hist[r * 8 + t]).toBeGreaterThan(0);
    });
  }
});

describe("cerebrum underside", () => {
  it("is curved in side view: temporal lobes hang below the front and back", () => {
    const c = PARTS.cerebrum;
    const bins = 10;
    const lowest = Array<number>(bins).fill(Infinity);
    for (let i = 0; i < 200; i++) {
      for (let j = 0; j < 400; j++) {
        const th = (Math.PI * (i + 0.5)) / 200;
        const ph = (2 * Math.PI * j) / 400;
        const dx = Math.sin(th) * Math.cos(ph);
        const dy = Math.cos(th);
        const dz = Math.sin(th) * Math.sin(ph);
        const R = surfaceRadius("cerebrum", dx, dy, dz);
        const y = c.centre[1] + dy * R;
        const z = c.centre[2] + dz * R;
        const b = Math.floor(((z - (c.centre[2] - c.rz)) / (2 * c.rz)) * bins);
        if (b >= 0 && b < bins) lowest[b] = Math.min(lowest[b]!, y);
      }
    }
    const mid = Math.min(...lowest.slice(3, 7));
    const front = Math.min(...lowest.slice(0, 2));
    const back = Math.min(...lowest.slice(8));
    expect(mid).toBeLessThan(front - 0.12);
    expect(mid).toBeLessThan(back - 0.12);
  });
});
