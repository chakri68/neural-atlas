import { describe, expect, it } from "vitest";
import golden from "../../../../examples/fixtures/rank-to-disc-golden.json";
import {
  profiles,
  rankToDisc,
  samplePositions,
  topTwoComponents,
} from "./layoutMath";

describe("samplePositions", () => {
  it("handles empty and small inputs", () => {
    expect(samplePositions([], 64)).toEqual([]);
    const ten = Array.from({ length: 10 }, (_, i) => i);
    expect(samplePositions(ten, 64)).toEqual(ten);
  });
  it("samples 200 down to 64 keeping the ends", () => {
    const src = Array.from({ length: 200 }, (_, i) => i * 2 + 1);
    const s = samplePositions(src, 64);
    expect(s).toHaveLength(64);
    expect(s[0]).toBe(1);
    expect(s[63]).toBe(399);
    for (let i = 1; i < s.length; i++) expect(s[i]!).toBeGreaterThan(s[i - 1]!);
  });
});

describe("profiles", () => {
  const width = 3;
  // 4 positions x 3 neurons
  const data = new Float32Array([1, 5, 0, 2, 5, 3, 4, 5, NaN, 8, 5, 1]);
  const out = profiles(data, width, [0, 1, 2, 3], 1);
  const row = (n: number) => Array.from(out.subarray(n * 4, n * 4 + 4));
  it("constant row is all zeros", () => {
    expect(row(1)).toEqual([0, 0, 0, 0]);
  });
  it("rows are z-scored; non-finite counts as 0", () => {
    for (const n of [0, 2]) {
      const r = row(n);
      const mean = r.reduce((a, b) => a + b, 0) / 4;
      const sd = Math.sqrt(r.reduce((a, b) => a + (b - mean) ** 2, 0) / 4);
      expect(mean).toBeCloseTo(0, 5);
      expect(sd).toBeCloseTo(1, 5);
    }
    const withNaN = profiles(
      new Float32Array([NaN, 1, 0, 1]),
      1,
      [0, 1, 2, 3],
      1,
    );
    const withZero = profiles(
      new Float32Array([0, 1, 0, 1]),
      1,
      [0, 1, 2, 3],
      1,
    );
    expect(Array.from(withNaN)).toEqual(Array.from(withZero));
  });
});

describe("topTwoComponents", () => {
  const width = 100;
  const P = 10;
  const prof = new Float32Array(width * P);
  for (let n = 0; n < width; n++)
    for (let p = 0; p < P; p++) {
      const high = n < 50 ? p < 5 : p >= 5;
      prof[n * P + p] = (high ? 1 : -1) + ((n * 7 + p * 3) % 5) * 0.01;
    }
  it("separates planted clusters on component 1", () => {
    const s = topTwoComponents(prof, width, P);
    expect(s).toHaveLength(2 * width);
    const a = Array.from(s.subarray(0, 50));
    const b = Array.from(s.subarray(50, 100));
    const [amin, amax] = [Math.min(...a), Math.max(...a)];
    const [bmin, bmax] = [Math.min(...b), Math.max(...b)];
    expect(amax < bmin || bmax < amin).toBe(true);
  });
  it("is deterministic", () => {
    expect(topTwoComponents(prof, width, P)).toEqual(
      topTwoComponents(prof, width, P),
    );
  });
});

describe("rankToDisc", () => {
  it("stays inside the unit disc", () => {
    const n = 500;
    const xy = new Float32Array(2 * n);
    for (let i = 0; i < n; i++) {
      xy[2 * i] = Math.sin(i * 1.3) * 10;
      xy[2 * i + 1] = Math.cos(i * 0.7) * 3;
    }
    const d = rankToDisc(xy);
    for (let i = 0; i < n; i++)
      expect(d[2 * i]! ** 2 + d[2 * i + 1]! ** 2).toBeLessThanOrEqual(1 + 1e-6);
  });
  it("ranks ties stably and equally", () => {
    const d = rankToDisc(new Float32Array([1, 0, 1, 1, 1, 2]));
    expect(d[0]).toBeCloseTo(d[2]!, 6);
    expect(d[2]).toBeCloseTo(d[4]!, 6);
  });
  it("maps a single point to the origin", () => {
    expect(Array.from(rankToDisc(new Float32Array([3, 4])))).toEqual([0, 0]);
  });
  it("matches the golden values shared with the Python port", () => {
    for (const c of golden.cases) {
      const d = Array.from(rankToDisc(new Float32Array(c.xy)));
      expect(d, c.name).toEqual(c.disc);
    }
  });
});
