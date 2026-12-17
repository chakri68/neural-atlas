import { describe, expect, it } from "vitest";
import { BrainRenderer, packIndex, TEX_WIDTH } from "./renderer";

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
