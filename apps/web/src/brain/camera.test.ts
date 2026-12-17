import { describe, expect, it } from "vitest";
import { defaultCamera, fit, focusOn, orbit, viewProj, zoom } from "./camera";
import { BOUND_RADIUS, buildPositions } from "./geometry";

function apply(m: Float32Array, p: [number, number, number]) {
  const out = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++)
    out[r] = m[r]! * p[0] + m[4 + r]! * p[1] + m[8 + r]! * p[2] + m[12 + r]!;
  return out as [number, number, number, number];
}

describe("orbit camera", () => {
  it("has the default pose", () => {
    const c = defaultCamera();
    expect(c.yaw).toBe(-1.3);
    expect(c.pitch).toBe(0.35);
    expect(c.distance).toBeGreaterThanOrEqual(1.2);
    expect(c.distance).toBeLessThanOrEqual(12);
    expect(fit()).toEqual(c);
  });
  it("clamps pitch and distance", () => {
    const c = defaultCamera();
    expect(orbit(c, 0, 100).pitch).toBe(1.4);
    expect(orbit(c, 0, -100).pitch).toBe(-1.4);
    expect(orbit(c, 0.5, 0).yaw).toBeCloseTo(-0.8);
    expect(zoom(c, 0.001).distance).toBe(1.2);
    expect(zoom(c, 1000).distance).toBe(12);
    expect(zoom(c, 2).distance).toBeCloseTo(Math.min(12, c.distance * 2));
  });
  it("maps the origin to clip-space centre", () => {
    const [x, y, , w] = apply(viewProj(defaultCamera(), 1.5), [0, 0, 0]);
    expect(w).toBeGreaterThan(0);
    expect(x / w).toBeCloseTo(0);
    expect(y / w).toBeCloseTo(0);
  });
  it("keeps the whole brain on screen at the default distance", () => {
    const m = viewProj(defaultCamera(), 1);
    const pos = buildPositions(
      Array.from({ length: 26 }, () => 400),
      Array(26).fill(null),
    );
    for (let i = 0; i < pos.length; i += 3) {
      const [x, y, , w] = apply(m, [pos[i]!, pos[i + 1]!, pos[i + 2]!]);
      expect(Math.abs(x / w)).toBeLessThan(1);
      expect(Math.abs(y / w)).toBeLessThan(1);
    }
  });
  it("fits the bounding sphere from the geometry", () => {
    const c = defaultCamera();
    expect(c.distance).toBeCloseTo(
      (BOUND_RADIUS * 1.1) / Math.sin(Math.PI / 8),
      9,
    );
  });
  it("focusOn centres the point direction at distance 2.2", () => {
    const p: [number, number, number] = [0.5, 0.3, -0.8];
    const c = focusOn(defaultCamera(), p);
    expect(c.distance).toBe(2.2);
    const [x, y, , w] = apply(viewProj(c, 1), p);
    expect(x / w).toBeCloseTo(0);
    expect(y / w).toBeCloseTo(0);
  });
});
