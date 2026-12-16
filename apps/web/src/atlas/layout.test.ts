import { describe, expect, it } from "vitest";
import {
  GUTTER,
  LAYER_GAP,
  componentWidths,
  cameraUnmoved,
  fitCamera,
  hoverPosition,
  insetMargins,
  hoverUnit,
  tileGeometry,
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
    const L = unitsLayout(Array<number>(3).fill(48));
    expect(L.layerRows).toEqual([1, 1, 1]);
    for (let c = 0; c < 128; c++) {
      const hit = pickUnit(L, GUTTER + c + 0.5, 0.5);
      expect(hit).toEqual(c < 48 ? { layer: 0, unit: c } : null);
    }
  });

  it("places unit 6911 of a width-6912 layer at (127, 53)", () => {
    const L = unitsLayout(Array<number>(26).fill(6912));
    expect(L.layerRows[0]).toBe(54);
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
    const L = unitsLayout(Array<number>(3).fill(256));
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
    const L = unitsLayout(Array<number>(2).fill(300));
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
    expect(layerDataRects(unitsLayout(Array<number>(3).fill(48)), 1)).toEqual([
      { x: GUTTER, y: 5, w: 48, h: 1 },
    ]);
    expect(layerDataRects(unitsLayout(Array<number>(1).fill(6912)), 0)).toEqual(
      [{ x: GUTTER, y: 0, w: 128, h: 54 }],
    );
    expect(layerDataRects(unitsLayout(Array<number>(1).fill(300)), 0)).toEqual([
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

describe("cameraUnmoved", () => {
  const fit = { scale: 4, cx: 100, cy: 50 };
  it("is true at the fitted camera and within half a pixel", () => {
    expect(cameraUnmoved({ ...fit }, fit)).toBe(true);
    expect(cameraUnmoved({ ...fit, cx: 100.1 }, fit)).toBe(true);
  });
  it("is false after a pan or a zoom, or with no fit recorded", () => {
    expect(cameraUnmoved({ ...fit, cx: 101 }, fit)).toBe(false);
    expect(cameraUnmoved({ ...fit, scale: 4.1 }, fit)).toBe(false);
    expect(cameraUnmoved(fit, null)).toBe(false);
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

describe("fit insets", () => {
  it("adds insets to the base margin", () => {
    expect(
      insetMargins(
        { left: 8, right: 16, top: 16, bottom: 16 },
        { top: 52, bottom: 48, right: 136 },
      ),
    ).toEqual({ left: 8, right: 152, top: 68, bottom: 64 });
    expect(insetMargins({ left: 1, right: 2, top: 3, bottom: 4 })).toEqual({
      left: 1,
      right: 2,
      top: 3,
      bottom: 4,
    });
  });

  it("keeps the fitted world out of the inset bands", () => {
    const m = insetMargins(
      { left: 8, right: 16, top: 16, bottom: 16 },
      { top: 52, bottom: 48, right: 136 },
    );
    const world = { w: 100, h: 400 };
    const screen = { w: 800, h: 600 };
    const cam = fitCamera(world, screen, m);
    const top = cam.y;
    const bottom = cam.y + world.h * cam.scale;
    const right = cam.x + world.w * cam.scale;
    expect(top).toBeGreaterThanOrEqual(m.top);
    expect(bottom).toBeLessThanOrEqual(screen.h - m.bottom);
    expect(right).toBeLessThanOrEqual(screen.w - m.right);
  });
});

describe("per-layer widths", () => {
  it("reads widths per kind and layer from model.json components", () => {
    const comps = [
      { kind: "mlp.intermediate", layer: 0, width: 48 },
      { kind: "mlp.intermediate", layer: 2, width: 300 },
      { kind: "resid", layer: 1, width: 7 },
    ];
    expect(componentWidths(comps, "mlp.intermediate", 3)).toEqual([
      48,
      null,
      300,
    ]);
  });

  it("stacks layers of different widths by their own row counts", () => {
    const L = unitsLayout([48, 300, 129]);
    expect(L.layerRows).toEqual([1, 3, 2]);
    expect(L.tops).toEqual([0, 5, 12]);
    expect(L.worldHeight).toBe(14);
    expect(pickUnit(L, GUTTER + 0.5, 5.5)).toEqual({ layer: 1, unit: 0 });
    expect(pickUnit(L, GUTTER + 43.5, 7.5)).toEqual({ layer: 1, unit: 299 });
    expect(pickUnit(L, GUTTER + 44.5, 7.5)).toBeNull();
    expect(pickUnit(L, GUTTER + 0.5, 13.5)).toEqual({ layer: 2, unit: 128 });
    expect(pickUnit(L, GUTTER + 1.5, 13.5)).toBeNull();
    expect(pickUnit(L, GUTTER + 0.5, 9.5)).toBeNull();
    expect(unitRect(L, 2, 128)).toEqual({ x: GUTTER, y: 13, w: 1, h: 1 });
    expect(layerDataRects(L, 2)).toEqual([
      { x: GUTTER, y: 12, w: 128, h: 1 },
      { x: GUTTER, y: 13, w: 1, h: 1 },
    ]);
  });
});

describe("tileGeometry", () => {
  it("maps pooled cell (i, j) onto world cells [i*2^k, (i+1)*2^k) for 54 rows", () => {
    const L = unitsLayout(Array<number>(2).fill(6912));
    for (const level of [1, 2, 3]) {
      const n = 2 ** level;
      const tileCols = Math.ceil(128 / n);
      const tileRows = Math.ceil(54 / n);
      const g = tileGeometry(L, 1, level, tileCols, tileRows);
      // The sprite covers exactly the layer grid: nothing spills into the gap.
      expect(g.rect).toEqual({ x: GUTTER, y: 58, w: 128, h: 54 });
      // The texture frame is the part of the tile that lies over the grid.
      expect(g.frame).toEqual({ w: 128 / n, h: 54 / n });
      expect(g.frame.h).toBeLessThanOrEqual(tileRows);
      // One texel spans exactly 2^k world cells in both directions.
      expect(g.rect.w / g.frame.w).toBe(n);
      expect(g.rect.h / g.frame.h).toBe(n);
      const j = tileRows - 1;
      const y0 = g.rect.y + j * (g.rect.h / g.frame.h);
      expect(y0).toBe(58 + j * n);
    }
  });

  it("uses the whole tile at full resolution", () => {
    const L = unitsLayout([48]);
    expect(tileGeometry(L, 0, 0, 128, 1)).toEqual({
      rect: { x: GUTTER, y: 0, w: 128, h: 1 },
      frame: { w: 128, h: 1 },
    });
  });
});

describe("hover", () => {
  const L = unitsLayout(Array<number>(3).fill(48));
  const all = () => true;

  it("reports a recorded unit without a flag", () => {
    expect(hoverUnit(L, GUTTER + 5.5, 5.5, true, all)).toEqual({
      layer: 1,
      unit: 5,
    });
  });

  it("derives Not recorded from the position, not from what is drawn", () => {
    expect(hoverUnit(L, GUTTER + 5.5, 5.5, false, all)).toEqual({
      layer: 1,
      unit: 5,
      notRecorded: true,
    });
  });

  it("marks a missing layer as Not recorded", () => {
    expect(hoverUnit(L, GUTTER + 5.5, 5.5, true, (l) => l !== 1)).toEqual({
      layer: 1,
      unit: 5,
      notRecorded: true,
    });
  });

  it("at a pooled level reports the cell's neuron count instead of one unit", () => {
    // Width 48 is one row of 48 units; a level-2 cell is 4 columns by (clipped) 1 row.
    expect(hoverUnit(L, GUTTER + 5.5, 5.5, true, all, 2)).toMatchObject({
      layer: 1,
      pooled: 4,
    });
    // The last block of a 48-wide row is full; a level-3 block at columns 40..47 holds 8.
    expect(hoverUnit(L, GUTTER + 45.5, 5.5, true, all, 3)).toMatchObject({
      pooled: 8,
    });
    expect(hoverUnit(L, GUTTER + 5.5, 5.5, true, all, 0)).not.toHaveProperty(
      "pooled",
    );
  });

  it("returns null for trailing cells even at an unrecorded position", () => {
    expect(hoverUnit(L, GUTTER + 50.5, 5.5, false, all)).toBeNull();
  });

  it("overview: maps rows to layer ids and flags unrecorded tokens", () => {
    const O = overviewLayout(2, 4);
    const rec = (p: number) => p < 3;
    expect(hoverPosition(O, 1.5, 1.5, [0, 5], rec)).toEqual({
      layer: 5,
      position: 1,
    });
    expect(hoverPosition(O, 3.5, 0.5, [0, 5], rec)).toEqual({
      layer: 0,
      position: 3,
      notRecorded: true,
    });
    expect(hoverPosition(O, 4.5, 0.5, [0, 5], rec)).toBeNull();
  });
});
