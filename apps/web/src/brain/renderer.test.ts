import { describe, expect, it } from "vitest";
import {
  BrainRenderer,
  depthFade,
  GREY_RGBA,
  isGrey,
  packIndex,
  TEX_WIDTH,
  valueWeight,
} from "./renderer";

describe("packIndex", () => {
  it("packs into a 2048-wide texture", () => {
    expect(TEX_WIDTH).toBe(2048);
    expect(packIndex(0)).toEqual([0, 0]);
    expect(packIndex(2047)).toEqual([2047, 0]);
    expect(packIndex(2048)).toEqual([0, 1]);
    expect(packIndex(4095)).toEqual([2047, 1]);
  });
});

describe("BrainRenderer", () => {
  it("throws webgl2 without a context", () => {
    const canvas = document.createElement("canvas");
    expect(() => new BrainRenderer(canvas)).toThrow("webgl2");
  });
});

describe("valueWeight", () => {
  it("maps brightness 0 to (0.55 size, 0.35 alpha) and 1 to (1, 1)", () => {
    const [s0, a0] = valueWeight(0);
    expect(s0).toBeCloseTo(0.55, 6);
    expect(a0).toBeCloseTo(0.35, 6);
    expect(valueWeight(1)).toEqual([1, 1]);
  });
  it("is monotonic and clamped", () => {
    let prev = valueWeight(0);
    for (let k = 1; k <= 100; k++) {
      const w = valueWeight(k / 100);
      expect(w[0]).toBeGreaterThanOrEqual(prev[0]);
      expect(w[1]).toBeGreaterThanOrEqual(prev[1]);
      prev = w;
    }
    expect(valueWeight(-1)).toEqual(valueWeight(0));
    expect(valueWeight(2)).toEqual(valueWeight(1));
  });
});

describe("depthFade", () => {
  it("is 1 at the near side and 0.35 at the far side, monotonic", () => {
    expect(depthFade(0)).toBe(1);
    expect(depthFade(1)).toBeCloseTo(0.35, 6);
    let prev = depthFade(0);
    for (let k = 1; k <= 100; k++) {
      const f = depthFade(k / 100);
      expect(f).toBeLessThanOrEqual(prev);
      prev = f;
    }
    expect(depthFade(-0.5)).toBe(1);
    expect(depthFade(1.5)).toBeCloseTo(0.35, 6);
  });
});

describe("isGrey", () => {
  it("marks exactly the unrecorded grey texel", () => {
    expect(isGrey(GREY_RGBA)).toBe(true);
    expect(isGrey([0x3a, 0x35, 0x30, 255])).toBe(false);
    expect(isGrey([0, 0, 0, 255])).toBe(false);
  });
});
