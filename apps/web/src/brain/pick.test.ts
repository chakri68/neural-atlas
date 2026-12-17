import { describe, expect, it } from "vitest";
import { defaultCamera, eye, NEAR, viewProj } from "./camera";
import { nearest, projectAll } from "./pick";

describe("projectAll", () => {
  it("projects the origin to the canvas centre and NaN behind the camera", () => {
    const cam = defaultCamera();
    const m = viewProj(cam, 2);
    const positions = new Float32Array([0, 0, 0, 0, 0, 0]);
    // A point far behind the camera along its view direction
    const back = 50;
    positions[3] = back * Math.cos(cam.pitch) * Math.sin(cam.yaw);
    positions[4] = back * Math.sin(cam.pitch);
    positions[5] = back * Math.cos(cam.pitch) * Math.cos(cam.yaw);
    const out = new Float32Array(4);
    projectAll(positions, m, 400, 200, out);
    expect(out[0]).toBeCloseTo(200);
    expect(out[1]).toBeCloseTo(100);
    expect(Number.isNaN(out[2])).toBe(true);
    expect(Number.isNaN(out[3])).toBe(true);
  });
});

describe("nearest", () => {
  it("finds a planted point within 8 px and rejects beyond", () => {
    const screen = new Float32Array([10, 10, 100, 100, 300, 50]);
    expect(nearest(screen, 105, 104)).toBe(1);
    expect(nearest(screen, 100, 109)).toBe(-1);
    expect(nearest(screen, 200, 200)).toBe(-1);
  });
  it("works across bucket boundaries", () => {
    const screen = new Float32Array([31, 31]);
    expect(nearest(screen, 34, 34)).toBe(0);
    expect(nearest(screen, 28, 28)).toBe(0);
  });
  it("ignores NaN entries", () => {
    const screen = new Float32Array([NaN, NaN, 50, 50]);
    expect(nearest(screen, 50, 50)).toBe(1);
    expect(nearest(new Float32Array([NaN, NaN]), 0, 0)).toBe(-1);
  });
  it("picks the closest among candidates", () => {
    const screen = new Float32Array([50, 50, 53, 50, 47, 50, 51, 50]);
    expect(nearest(screen, 51.2, 50)).toBe(3);
    expect(nearest(screen, 46, 50)).toBe(2);
  });
  it("honours maxPx", () => {
    const screen = new Float32Array([50, 50]);
    expect(nearest(screen, 60, 50, 12)).toBe(0);
    expect(nearest(screen, 60, 50)).toBe(-1);
  });
});

describe("depth-aware picking", () => {
  it("prefers the nearer of overlapping points at different depths", () => {
    // Point 0 is far (w = 9) and exactly under the cursor; point 1 is near
    // (w = 4) and 1.5 px away. Both are within the front radius.
    const screen = new Float32Array([100, 100, 101.5, 100]);
    const depth = new Float32Array([9, 4]);
    expect(nearest(screen, 100, 100)).toBe(0);
    expect(nearest(screen, 100, 100, 8, depth)).toBe(1);
  });
  it("falls back to the nearest in 2D when nothing is within the front radius", () => {
    const screen = new Float32Array([106, 100, 100, 107]);
    const depth = new Float32Array([9, 4]);
    expect(nearest(screen, 100, 100, 8, depth)).toBe(0);
  });
  it("projectAll writes clip w as depth", () => {
    const cam = defaultCamera();
    const [ex, ey, ez] = eye(cam);
    const positions = new Float32Array([0, 0, 0, ex * 0.5, ey * 0.5, ez * 0.5]);
    const screen = new Float32Array(4);
    const depth = new Float32Array(2);
    projectAll(positions, viewProj(cam, 1), 200, 200, screen, depth);
    expect(depth[0]).toBeCloseTo(cam.distance, 4);
    expect(depth[1]).toBeCloseTo(cam.distance / 2, 4);
  });
});

describe("projectAll + nearest", () => {
  it("rebuilds the grid after each projection", () => {
    const positions = new Float32Array([0, 0, 0, 0.5, 0, 0]);
    const screen = new Float32Array(4);
    const cam = defaultCamera();
    projectAll(positions, viewProj(cam, 1), 300, 300, screen);
    expect(nearest(screen, 150, 150)).toBe(0);
    const sx = screen[2]!;
    const sy = screen[3]!;
    expect(nearest(screen, sx, sy)).toBe(1);
    // Turn the camera: the old spot of point 1 no longer hits it.
    projectAll(
      positions,
      viewProj({ ...cam, yaw: cam.yaw + 1 }, 1),
      300,
      300,
      screen,
    );
    expect(nearest(screen, 150, 150)).toBe(0);
    expect(Math.hypot(screen[2]! - sx, screen[3]! - sy)).toBeGreaterThan(8);
    expect(nearest(screen, sx, sy)).toBe(-1);
    expect(nearest(screen, screen[2]!, screen[3]!)).toBe(1);
  });
});

describe("near-plane clipping", () => {
  it("treats points at or closer than the near plane as not pickable", () => {
    const cam = defaultCamera();
    const [ex, ey, ez] = eye(cam);
    // Points on the eye-to-origin ray at view depth d.
    const at = (d: number) => {
      const f = 1 - d / cam.distance;
      return [ex * f, ey * f, ez * f];
    };
    const positions = new Float32Array([
      ...at(NEAR * 0.5),
      ...at(NEAR),
      ...at(NEAR * 4),
    ]);
    const out = new Float32Array(6);
    projectAll(positions, viewProj(cam, 1), 200, 200, out);
    expect(Number.isNaN(out[0])).toBe(true);
    expect(Number.isNaN(out[2])).toBe(true);
    expect(out[4]).toBeCloseTo(100);
    expect(out[5]).toBeCloseTo(100);
  });
});
