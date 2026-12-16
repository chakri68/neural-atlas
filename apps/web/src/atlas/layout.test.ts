import { describe, expect, it } from "vitest";
import {
  GUTTER,
  LAYER_GAP,
  fitCamera,
  layerDataRects,
  layerTop,
  nonFiniteCells,
  overviewLayout,
  pickPosition,
  pickUnit,
  unitRect,
  unitsLayout,
} from "./layout";

describe("units layout", () => {
  it("picks units 0-47 of a width-48 layer and nothing in the trailing cells", () => {
    const L = unitsLayout(3, 48);
    expect(L.rows).toBe(1);
    for (let c = 0; c < 128; c++) {
      const hit = pickUnit(L, GUTTER + c + 0.5, 0.5);
      expect(hit).toEqual(c < 48 ? { layer: 0, unit: c } : null);
    }
  });

  it("places unit 6911 of a width-6912 layer at (127, 53)", () => {
    const L = unitsLayout(26, 6912);
    expect(L.rows).toBe(54);
    const r = unitRect(L, 0, 6911);
    expect(r).toEqual({ x: GUTTER + 127, y: 53, w: 1, h: 1 });
    expect(pickUnit(L, GUTTER + 127.5, 53.5)).toEqual({
      layer: 0,
      unit: 6911,
    });
    const r2 = unitRect(L, 2, 130);
    expect(r2).toEqual({
      x: GUTTER + 2,
      y: 2 * (54 + LAYER_GAP) + 1,
      w: 1,
      h: 1,
    });
    expect(pickUnit(L, r2.x + 0.5, r2.y + 0.5)).toEqual({
      layer: 2,
      unit: 130,
    });
  });

  it("stacks layers with a 4-cell gap that is not pickable", () => {
    const L = unitsLayout(3, 256);
    expect(layerTop(L, 0)).toBe(0);
    expect(layerTop(L, 1)).toBe(6);
    expect(layerTop(L, 2)).toBe(12);
    expect(L.worldHeight).toBe(14);
    expect(L.worldWidth).toBe(GUTTER + 128);
    for (const y of [2.5, 3.5, 4.5, 5.5]) {
      expect(pickUnit(L, GUTTER + 10.5, y)).toBeNull();
    }
    expect(pickUnit(L, GUTTER + 10.5, 6.5)).toEqual({ layer: 1, unit: 10 });
  });

  it("does not pick the gutter, outside the world, or past the last layer", () => {
    const L = unitsLayout(2, 300);
    expect(pickUnit(L, 3, 0.5)).toBeNull();
    expect(pickUnit(L, GUTTER - 0.01, 0.5)).toBeNull();
    expect(pickUnit(L, GUTTER + 128.5, 0.5)).toBeNull();
    expect(pickUnit(L, GUTTER + 1, -0.5)).toBeNull();
    expect(pickUnit(L, GUTTER + 1, L.worldHeight + 1)).toBeNull();
    // Row 2 of a width-300 layer holds units 256..299 only.
    expect(pickUnit(L, GUTTER + 43.5, 2.5)).toEqual({ layer: 0, unit: 299 });
    expect(pickUnit(L, GUTTER + 44.5, 2.5)).toBeNull();
  });

  it("gives hatch rects that cover data cells only, never trailing cells", () => {
    expect(layerDataRects(unitsLayout(3, 48), 1)).toEqual([
      { x: GUTTER, y: 5, w: 48, h: 1 },
    ]);
    expect(layerDataRects(unitsLayout(1, 6912), 0)).toEqual([
      { x: GUTTER, y: 0, w: 128, h: 54 },
    ]);
    expect(layerDataRects(unitsLayout(1, 300), 0)).toEqual([
      { x: GUTTER, y: 0, w: 128, h: 2 },
      { x: GUTTER, y: 2, w: 44, h: 1 },
    ]);
  });
});

describe("overview layout", () => {
  it("maps (x, y) to (position, layer)", () => {
    const L = overviewLayout(3, 14);
    expect(L.worldWidth).toBe(14);
    expect(L.worldHeight).toBe(3);
    expect(pickPosition(L, 0.2, 0.2)).toEqual({ layer: 0, position: 0 });
    expect(pickPosition(L, 13.9, 2.9)).toEqual({ layer: 2, position: 13 });
    expect(pickPosition(L, 5.5, 1.5)).toEqual({ layer: 1, position: 5 });
    expect(pickPosition(L, 14.1, 1)).toBeNull();
    expect(pickPosition(L, -0.1, 1)).toBeNull();
    expect(pickPosition(L, 1, 3.01)).toBeNull();
  });
});

describe("nonFiniteCells", () => {
  it("finds cells painted in the non-finite colour", () => {
    const rgba = new Uint8ClampedArray(4 * 4);
    rgba.set([0xff, 0x6a, 0x2b, 255], 4);
    rgba.set([255, 176, 0, 255], 8);
    rgba.set([0xff, 0x6a, 0x2b, 89], 12);
    expect(nonFiniteCells(rgba)).toEqual([1, 3]);
  });
});

describe("fitCamera", () => {
  it("fits the world inside the screen minus margins and centres it", () => {
    const cam = fitCamera(
      { w: 100, h: 50 },
      { w: 600, h: 400 },
      { left: 80, right: 20, top: 20, bottom: 20 },
    );
    expect(cam.scale).toBe(5);
    // The world centre lands in the centre of the margin box.
    expect(cam.x + 50 * cam.scale).toBe(80 + 250);
    expect(cam.y + 25 * cam.scale).toBe(20 + 180);
  });
});
