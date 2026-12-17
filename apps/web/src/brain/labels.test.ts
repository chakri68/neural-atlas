import { describe, expect, it } from "vitest";
import { defaultCamera, orbit, viewProj } from "./camera";
import { bandPoint, buildPositions } from "./geometry";
import {
  LABEL_BOX,
  labelBox,
  placeLabels,
  tipCorner,
  type PlacedLabel,
} from "./labels";

const W = 1000;
const H = 700;
const place = (layers: number, has = (_l: number) => true) =>
  placeLabels(viewProj(defaultCamera(), W / H), layers, W, H, has);

const box = (p: PlacedLabel) => labelBox(p);

/** Screen points of the shape: every band's surface, densely, and the dots. */
function shapeOnScreen(m: Float32Array, layers: number): [number, number][] {
  const pts: number[] = [];
  for (let l = 0; l < layers; l++)
    for (let i = 0; i <= 24; i++)
      for (let j = 0; j <= 24; j++) {
        const u = -1 + i / 12;
        const v = -1 + j / 12;
        if (u * u + v * v > 1) continue;
        pts.push(...bandPoint(l, layers, u, v, 0));
      }
  const dots = buildPositions(
    Array<number>(layers).fill(400),
    Array<null>(layers).fill(null),
  );
  const all = [...pts, ...dots];
  const out: [number, number][] = [];
  for (let k = 0; k < all.length; k += 3) {
    const [x, y, z] = [all[k]!, all[k + 1]!, all[k + 2]!];
    const cw = m[3]! * x + m[7]! * y + m[11]! * z + m[15]!;
    out.push([
      ((m[0]! * x + m[4]! * y + m[8]! * z + m[12]!) / cw + 1) * (W / 2),
      (1 - (m[1]! * x + m[5]! * y + m[9]! * z + m[13]!) / cw) * (H / 2),
    ]);
  }
  return out;
}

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
    expect(new Set(shown.map((p) => p.side)).size).toBe(2);
    // Every k-th block from block 0.
    const layers = shown.map((p) => p.layer);
    const k = layers[1]! - layers[0]!;
    expect(layers[0]).toBe(0);
    layers.forEach((l, i) => expect(l).toBe(i * k));
  });

  it("shows every block when there is room", () => {
    const out = place(3);
    expect(out.every((p) => p !== null)).toBe(true);
  });

  it("keeps every label box off the shape, so labels never cover dots", () => {
    const cams = [
      defaultCamera(),
      orbit(defaultCamera(), -0.27, -0.35),
      orbit(defaultCamera(), 0, 1.0),
    ];
    for (const [ci, cam] of cams.entries()) {
      for (const layers of [3, 26]) {
        const m = viewProj(cam, W / H);
        const out = placeLabels(m, layers, W, H, () => true);
        const shown = out.filter((p): p is PlacedLabel => p !== null);
        expect(shown.length, `camera ${ci}, ${layers} layers`).toBeGreaterThan(
          Math.min(2, layers - 1),
        );
        const shape = shapeOnScreen(m, layers);
        for (const p of shown) {
          const b = box(p);
          // With 3 px to spare on every side.
          const inside = shape.find(
            ([x, y]) =>
              x > b.x0 - 3 &&
              x < b.x0 + LABEL_BOX.w + 3 &&
              y > b.y0 - 3 &&
              y < b.y0 + LABEL_BOX.h + 3,
          );
          expect(
            inside,
            `camera ${ci}, ${layers} layers, block ${p.layer}`,
          ).toBeUndefined();
        }
      }
    }
  });

  it("skips layers without points", () => {
    const out = place(3, (l) => l !== 1);
    expect(out[1]).toBeNull();
  });
});

describe("placeLabels for parts", () => {
  it("places one label per part at its anchor's screen position, with the given box", () => {
    const m = viewProj(defaultCamera(), W / H);
    // Back first, front last: the reverse of block bands, so block anchors would not pass.
    const anchors: ([number, number, number] | null)[] = [
      [0.3, 0.8, 0.7],
      null,
      [0.3, 0.8, -0.9],
    ];
    const partBox = { w: 150, h: 24, gap: 6 };
    const out = placeLabels(
      m,
      anchors.length,
      W,
      H,
      (i) => anchors[i] !== null,
      {
        samples: (i) => [anchors[i]!],
        box: partBox,
      },
    );
    expect(out[1]).toBeNull();
    const shown = out.filter((p): p is PlacedLabel => p !== null);
    expect(shown).toHaveLength(2);
    for (const p of shown) {
      const b = labelBox(p, partBox);
      expect(b.x0).toBeGreaterThanOrEqual(0);
      expect(b.x0 + partBox.w).toBeLessThanOrEqual(W);
    }
    // Each label sits at its anchor's screen x (above/below) or y (beside).
    for (const p of shown) {
      const [x, y, z] = anchors[p.layer]!;
      const cw = m[3]! * x + m[7]! * y + m[11]! * z + m[15]!;
      const sx =
        ((m[0]! * x + m[4]! * y + m[8]! * z + m[12]!) / cw + 1) * (W / 2);
      const sy =
        (1 - (m[1]! * x + m[5]! * y + m[9]! * z + m[13]!) / cw) * (H / 2);
      if (p.side === "top" || p.side === "bottom")
        expect(p.x).toBeCloseTo(sx, 3);
      else expect(p.y).toBeCloseTo(sy, 3);
    }
  });
});

describe("placeLabels avoids rectangles", () => {
  it("never places a label box over an avoided rect", () => {
    const m = viewProj(defaultCamera(), W / H);
    const free = placeLabels(m, 26, W, H, () => true);
    const shown = free.filter((p): p is PlacedLabel => p !== null);
    // Avoid the box of the first shown label, enlarged.
    const b = labelBox(shown[0]!);
    const avoid = {
      x0: b.x0 - 4,
      y0: b.y0 - 4,
      x1: b.x0 + LABEL_BOX.w + 4,
      y1: b.y0 + LABEL_BOX.h + 4,
    };
    const out = placeLabels(m, 26, W, H, () => true, { avoid: [avoid] });
    for (const p of out) {
      if (!p) continue;
      const q = labelBox(p);
      const overlap =
        q.x0 < avoid.x1 &&
        q.x0 + LABEL_BOX.w > avoid.x0 &&
        q.y0 < avoid.y1 &&
        q.y0 + LABEL_BOX.h > avoid.y0;
      expect(overlap).toBe(false);
    }
    expect(out.some((p) => p !== null)).toBe(true);
  });
});

describe("tipCorner", () => {
  it("puts the tooltip in the free corner farthest from the patch", () => {
    expect(tipCorner({ x: 100, y: 100 }, 800, 600)).toBe("top-right");
    expect(tipCorner({ x: 100, y: 500 }, 800, 600)).toBe("top-right");
    expect(tipCorner({ x: 700, y: 100 }, 800, 600)).toBe("bottom-left");
    expect(tipCorner({ x: 700, y: 500 }, 800, 600)).toBe("top-left");
    expect(tipCorner(null, 800, 600)).toBe("top-left");
  });
});
