import { describe, expect, it } from "vitest";
import {
  BRAIN,
  buildPositions,
  placeholderUV,
  sheetPoint,
  slabZ,
} from "./geometry";

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

describe("slabZ", () => {
  it("spans front to back and is monotonic", () => {
    expect(slabZ(0, 26)).toBeCloseTo(-BRAIN.rz * 0.85);
    expect(slabZ(25, 26)).toBeCloseTo(BRAIN.rz * 0.85);
    for (let l = 1; l < 26; l++)
      expect(slabZ(l, 26)).toBeGreaterThan(slabZ(l - 1, 26));
  });
  it("puts a single layer in the middle", () => {
    expect(slabZ(0, 1)).toBe(0);
  });
});

describe("sheetPoint", () => {
  it("stays inside the ellipsoid envelope", () => {
    const r = rng(7);
    for (const layer of [0, 25]) {
      for (let i = 0; i < 1000; i++) {
        let u = 0;
        let v = 0;
        do {
          u = r() * 2 - 1;
          v = r() * 2 - 1;
        } while (u * u + v * v > 1);
        const [x, y, z] = sheetPoint(layer, 26, u, v, r() * 2 - 1);
        const e =
          (x * x) / BRAIN.rx ** 2 +
          (y * y) / BRAIN.ry ** 2 +
          (z * z) / BRAIN.rz ** 2;
        expect(e).toBeLessThanOrEqual(1.05);
      }
    }
  });
  it("bulges the centre toward the front", () => {
    const centre = sheetPoint(3, 26, 0, 0, 0)[2];
    const edge = sheetPoint(3, 26, 1, 0, 0)[2];
    expect(centre - edge).toBeCloseTo(0.08);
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
    // layer 0 point 0 uses the layout: x = u * rx * scale > 0
    expect(pos[0]!).toBeGreaterThan(0);
    expect(pos[3]!).toBeLessThan(0);
    // layer 1 (width null) contributes nothing; layer 2 follows layer 0
    const z0last = pos[2 * 3 + 2]!;
    const z2first = pos[3 * 3 + 2]!;
    expect(z2first).toBeGreaterThan(z0last);
    const [u, v] = placeholderUV(2, 0);
    const [x, y] = sheetPoint(2, 3, u, v, 0);
    expect(pos[9]!).toBeCloseTo(x, 5);
    expect(pos[10]!).toBeCloseTo(y, 5);
  });
  it("is deterministic", () => {
    const a = buildPositions([100, 50], [null, null]);
    const b = buildPositions([100, 50], [null, null]);
    expect(Array.from(a)).toEqual(Array.from(b));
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

describe("unit-disc clamp", () => {
  it("sheetPoint clamps (u, v) to r <= 1", () => {
    const a = sheetPoint(3, 26, 3, 4, 0);
    const b = sheetPoint(3, 26, 0.6, 0.8, 0);
    for (let k = 0; k < 3; k++) expect(a[k]).toBeCloseTo(b[k]!, 6);
  });
  it("buildPositions clamps out-of-disc layout coords", () => {
    const far = buildPositions([1], [new Float32Array([3, 4])]);
    const unit = buildPositions([1], [new Float32Array([0.6, 0.8])]);
    for (let k = 0; k < 3; k++) expect(far[k]).toBeCloseTo(unit[k]!, 6);
  });
});
