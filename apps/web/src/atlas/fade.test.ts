import { describe, expect, it } from "vitest";
import {
  easeOutCubic,
  fadeAlpha,
  lerpRect,
  SELECTION_MS,
  shouldCrossfade,
  TEXTURE_FADE_MS,
  VIEW_FADE_MS,
} from "./fade";

describe("durations", () => {
  it("match the motion constraints", () => {
    expect(TEXTURE_FADE_MS).toBe(120);
    expect(VIEW_FADE_MS).toBe(180);
    expect(SELECTION_MS).toBe(120);
  });
});

describe("easeOutCubic", () => {
  it("maps the endpoints and clamps outside [0, 1]", () => {
    expect(easeOutCubic(0)).toBe(0);
    expect(easeOutCubic(1)).toBe(1);
    expect(easeOutCubic(-1)).toBe(0);
    expect(easeOutCubic(2)).toBe(1);
  });

  it("rises monotonically and eases out", () => {
    const a = easeOutCubic(0.25);
    const b = easeOutCubic(0.5);
    const c = easeOutCubic(0.75);
    expect(0).toBeLessThan(a);
    expect(a).toBeLessThan(b);
    expect(b).toBeLessThan(c);
    expect(c).toBeLessThan(1);
    expect(b).toBeGreaterThan(0.5);
  });
});

describe("fadeAlpha", () => {
  it("runs from 0 to 1 over the duration", () => {
    expect(fadeAlpha(0, 120)).toBe(0);
    expect(fadeAlpha(120, 120)).toBe(1);
    expect(fadeAlpha(500, 120)).toBe(1);
    expect(fadeAlpha(60, 120)).toBeCloseTo(easeOutCubic(0.5));
  });

  it("is 1 for a zero or negative duration", () => {
    expect(fadeAlpha(500, 0)).toBe(1);
    expect(fadeAlpha(0, 0)).toBe(1);
    expect(fadeAlpha(0, -5)).toBe(1);
  });
});

describe("shouldCrossfade", () => {
  it("cross-fades a change that comes after the previous fade ended", () => {
    expect(shouldCrossfade(200, 120, false)).toBe(true);
    expect(shouldCrossfade(120, 120, false)).toBe(true);
  });

  it("skips the fade when changes come faster than it (rapid stepping)", () => {
    expect(shouldCrossfade(50, 120, false)).toBe(false);
    expect(shouldCrossfade(119, 120, false)).toBe(false);
  });

  it("never cross-fades under reduced motion", () => {
    expect(shouldCrossfade(200, 120, true)).toBe(false);
    expect(shouldCrossfade(Infinity, 120, true)).toBe(false);
  });

  it("cross-fades the first change (no previous one)", () => {
    expect(shouldCrossfade(Infinity, 120, false)).toBe(true);
  });
});

describe("lerpRect", () => {
  const a = { x: 0, y: 10, w: 2, h: 4 };
  const b = { x: 10, y: 0, w: 4, h: 2 };

  it("returns the endpoints at t = 0 and t = 1", () => {
    expect(lerpRect(a, b, 0)).toEqual(a);
    expect(lerpRect(a, b, 1)).toEqual(b);
  });

  it("interpolates every field at the midpoint", () => {
    expect(lerpRect(a, b, 0.5)).toEqual({ x: 5, y: 5, w: 3, h: 3 });
  });
});
