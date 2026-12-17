import { describe, expect, it } from "vitest";
import { defaultCamera, viewProj } from "./camera";
import { LABEL_BOX, placeLabels, type PlacedLabel } from "./labels";

const W = 1000;
const H = 700;
const place = (layers: number, has = (_l: number) => true) =>
  placeLabels(viewProj(defaultCamera(), W / H), layers, W, H, has);

const box = (p: PlacedLabel) => ({
  x0:
    p.side === "left" ? p.x - LABEL_BOX.gap - LABEL_BOX.w : p.x + LABEL_BOX.gap,
  y0: p.y - LABEL_BOX.h / 2,
});

describe("placeLabels", () => {
  it("never overlaps, uses both sides, and spreads evenly", () => {
    expect(LABEL_BOX.h).toBeGreaterThanOrEqual(24);
    const out = place(26);
    const shown = out.filter((p): p is PlacedLabel => p !== null);
    expect(shown.length).toBeGreaterThan(2);
    for (let i = 0; i < shown.length; i++)
      for (let j = i + 1; j < shown.length; j++) {
        const a = box(shown[i]!);
        const b = box(shown[j]!);
        const apart =
          Math.abs(a.x0 - b.x0) >= LABEL_BOX.w ||
          Math.abs(a.y0 - b.y0) >= LABEL_BOX.h;
        expect(apart, `${shown[i]!.layer} vs ${shown[j]!.layer}`).toBe(true);
      }
    expect(new Set(shown.map((p) => p.side))).toEqual(
      new Set(["left", "right"]),
    );
    // Every k-th block from block 0.
    const layers = shown.map((p) => p.layer);
    const k = layers[1]! - layers[0]!;
    expect(layers[0]).toBe(0);
    layers.forEach((l, i) => expect(l).toBe(i * k));
  });

  it("shows every block when there is room, on the cloud's silhouette", () => {
    const out = place(3);
    expect(out.every((p) => p !== null)).toBe(true);
    // Left labels sit left of right labels: anchored at the side extremes.
    const left = out.filter((p) => p!.side === "left").map((p) => p!.x);
    const right = out.filter((p) => p!.side === "right").map((p) => p!.x);
    expect(Math.max(...left)).toBeLessThan(Math.min(...right));
  });

  it("skips layers without points", () => {
    const out = place(3, (l) => l !== 1);
    expect(out[1]).toBeNull();
  });
});
