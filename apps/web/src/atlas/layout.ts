/** World geometry for the atlas (1 world unit = 1 cell) and world -> cell picking. Pure; no Pixi. */
import { GRID_COLS } from "../trace/pool";
import { NONFINITE_RGB } from "./colour";

/** Left label gutter of the units view, in cells. */
export const GUTTER = 24;
/** Vertical gap between stacked layers, in cells. */
export const LAYER_GAP = 4;

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface UnitCell {
  layer: number;
  unit: number;
}

export interface PositionCell {
  layer: number;
  position: number;
}

export interface UnitsLayout {
  view: "units";
  layers: number;
  /** Units per layer (index = layer). */
  widths: number[];
  /** Grid rows per layer: ceil(width / 128), at least 1. */
  layerRows: number[];
  /** y0 of each layer: layers stack top to bottom with a fixed gap. */
  tops: number[];
  cols: number;
  gutter: number;
  gap: number;
  worldWidth: number;
  worldHeight: number;
}

/**
 * A unit or position cell; `notRecorded` marks the unrecorded token or a missing layer.
 * `pooled` (units view, zoomed out) is how many neurons the drawn cell covers: its colour is the
 * largest |value| of them, so `unit` is only one member and must not be shown as its value.
 */
export type HoverCell = (UnitCell | PositionCell) & {
  notRecorded?: true;
  pooled?: number;
};

export interface OverviewLayout {
  view: "overview";
  layers: number;
  positions: number;
  worldWidth: number;
  worldHeight: number;
}

export type AtlasLayout = UnitsLayout | OverviewLayout;

export function unitsLayout(widths: number[]): UnitsLayout {
  const layerRows = widths.map((w) => Math.max(1, Math.ceil(w / GRID_COLS)));
  const tops: number[] = [];
  let y = 0;
  for (const r of layerRows) {
    tops.push(y);
    y += r + LAYER_GAP;
  }
  return {
    view: "units",
    layers: widths.length,
    widths,
    layerRows,
    tops,
    cols: GRID_COLS,
    gutter: GUTTER,
    gap: LAYER_GAP,
    worldWidth: GUTTER + GRID_COLS,
    worldHeight: Math.max(0, y - LAYER_GAP),
  };
}

/**
 * Width per layer for `kind`, from model.json components (index = layer; null when the layer
 * has no component of that kind).
 */
export function componentWidths(
  components: readonly { kind: string; layer: number; width: number }[],
  kind: string,
  layers: number,
): (number | null)[] {
  const out: (number | null)[] = Array.from({ length: layers }, () => null);
  for (const c of components)
    if (c.kind === kind && c.layer >= 0 && c.layer < layers)
      out[c.layer] = c.width;
  return out;
}

export function overviewLayout(
  layers: number,
  positions: number,
): OverviewLayout {
  return {
    view: "overview",
    layers,
    positions,
    worldWidth: positions,
    worldHeight: layers,
  };
}

/** y0(l): top row of layer `l`. */
export const layerTop = (L: UnitsLayout, layer: number): number =>
  L.tops[layer] ?? 0;

/** The full grid rectangle of a layer (cols x rows), where its tile sprite goes. */
export const layerRect = (L: UnitsLayout, layer: number): Rect => ({
  x: L.gutter,
  y: layerTop(L, layer),
  w: L.cols,
  h: L.layerRows[layer] ?? 1,
});

export const unitRect = (
  L: UnitsLayout,
  layer: number,
  unit: number,
): Rect => ({
  x: L.gutter + (unit % L.cols),
  y: layerTop(L, layer) + Math.floor(unit / L.cols),
  w: 1,
  h: 1,
});

export const positionRect = (
  _L: OverviewLayout,
  layer: number,
  position: number,
): Rect => ({ x: position, y: layer, w: 1, h: 1 });

/** The unit under a world point, or null for gutter, gaps, trailing cells and outside. */
export function pickUnit(
  L: UnitsLayout,
  wx: number,
  wy: number,
): UnitCell | null {
  const cx = Math.floor(wx - L.gutter);
  const ry = Math.floor(wy);
  if (cx < 0 || cx >= L.cols || ry < 0) return null;
  for (let layer = 0; layer < L.layers; layer++) {
    const row = ry - L.tops[layer]!;
    if (row < 0) return null;
    if (row >= L.layerRows[layer]!) continue;
    const unit = row * L.cols + cx;
    return unit < L.widths[layer]! ? { layer, unit } : null;
  }
  return null;
}

/**
 * Hover in the units view. "Not recorded" comes from the token and the layer alone, never from
 * what happens to be drawn, so it is right before the tile arrives.
 */
export function hoverUnit(
  L: UnitsLayout,
  wx: number,
  wy: number,
  positionRecorded: boolean,
  layerAvailable: (layer: number) => boolean,
  level = 0,
): HoverCell | null {
  const c = pickUnit(L, wx, wy);
  if (!c) return null;
  const cell: HoverCell =
    level > 0 ? { ...c, pooled: pooledCount(L, c, level) } : c;
  return positionRecorded && layerAvailable(c.layer)
    ? cell
    : { ...cell, notRecorded: true };
}

/** Units inside the level-`level` pooled cell that contains `c` (edge cells hold fewer). */
export function pooledCount(
  L: UnitsLayout,
  c: UnitCell,
  level: number,
): number {
  const span = 2 ** level;
  const width = L.widths[c.layer] ?? 0;
  const row = Math.floor(c.unit / L.cols);
  const col = c.unit % L.cols;
  const r0 = Math.floor(row / span) * span;
  const c0 = Math.floor(col / span) * span;
  let n = 0;
  for (let r = r0; r < r0 + span; r++) {
    const first = r * L.cols + c0;
    if (first >= width) break;
    n += Math.min(c0 + span, L.cols, width - r * L.cols) - c0;
  }
  return n;
}

/** Hover in the overview. `layerIds[row]` is the layer drawn in that row. */
export function hoverPosition(
  L: OverviewLayout,
  wx: number,
  wy: number,
  layerIds: readonly number[],
  tokenRecorded: (position: number) => boolean,
): HoverCell | null {
  const c = pickPosition(L, wx, wy);
  if (!c) return null;
  const cell = { layer: layerIds[c.layer] ?? c.layer, position: c.position };
  return tokenRecorded(c.position) ? cell : { ...cell, notRecorded: true };
}

/**
 * Where a (possibly pooled) layer tile goes. The sprite covers exactly the layer grid, and the
 * texture frame is the matching part of the tile, so texel (i, j) of a level-k tile lands on
 * world cells [i*2^k, (i+1)*2^k) and the round-up remainder is clipped instead of spilling into
 * the gap or stretching the cells.
 */
export function tileGeometry(
  L: UnitsLayout,
  layer: number,
  level: number,
  tileCols: number,
  tileRows: number,
): { rect: Rect; frame: { w: number; h: number } } {
  const rect = layerRect(L, layer);
  const n = 2 ** level;
  return {
    rect,
    frame: {
      w: Math.min(tileCols, rect.w / n),
      h: Math.min(tileRows, rect.h / n),
    },
  };
}

export function pickPosition(
  L: OverviewLayout,
  wx: number,
  wy: number,
): PositionCell | null {
  const position = Math.floor(wx);
  const layer = Math.floor(wy);
  if (position < 0 || position >= L.positions) return null;
  if (layer < 0 || layer >= L.layers) return null;
  return { layer, position };
}

/** Rectangles covering a layer's data cells only (never trailing empty cells). */
export function layerDataRects(L: UnitsLayout, layer: number): Rect[] {
  const top = layerTop(L, layer);
  const width = L.widths[layer] ?? 0;
  const full = Math.floor(width / L.cols);
  const rest = width % L.cols;
  const out: Rect[] = [];
  if (full > 0) out.push({ x: L.gutter, y: top, w: L.cols, h: full });
  if (rest > 0) out.push({ x: L.gutter, y: top + full, w: rest, h: 1 });
  return out;
}

/** Pixel indices of a worker tile painted in the non-finite colour. */
export function nonFiniteCells(rgba: Uint8ClampedArray): number[] {
  const out: number[] = [];
  for (let i = 0; i + 3 < rgba.length; i += 4) {
    if (
      rgba[i + 3]! > 0 &&
      rgba[i] === NONFINITE_RGB[0] &&
      rgba[i + 1] === NONFINITE_RGB[1] &&
      rgba[i + 2] === NONFINITE_RGB[2]
    )
      out.push(i / 4);
  }
  return out;
}

export interface Margins {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

/** Camera: screen = world * scale + (x, y). */
export interface Camera {
  scale: number;
  x: number;
  y: number;
}

/** Adds overlay insets (px that must stay clear of content) to a base margin. */
export function insetMargins(
  base: Margins,
  insets?: Partial<Margins>,
): Margins {
  return {
    left: base.left + (insets?.left ?? 0),
    right: base.right + (insets?.right ?? 0),
    top: base.top + (insets?.top ?? 0),
    bottom: base.bottom + (insets?.bottom ?? 0),
  };
}

/**
 * True when the camera `now` is where `fitted` put it, to within half a screen pixel and a
 * negligible zoom difference: the user has not panned or zoomed since that fit.
 */
export function cameraUnmoved(
  now: { scale: number; cx: number; cy: number },
  fitted: { scale: number; cx: number; cy: number } | null,
): boolean {
  if (!fitted) return false;
  return (
    Math.abs(now.scale / fitted.scale - 1) < 1e-3 &&
    Math.abs(now.cx - fitted.cx) * fitted.scale < 0.5 &&
    Math.abs(now.cy - fitted.cy) * fitted.scale < 0.5
  );
}

/** Fit a world of size `world` into `screen` minus `margin`, centred in the remaining box. */
export function fitCamera(
  world: { w: number; h: number },
  screen: { w: number; h: number },
  margin: Margins,
): Camera {
  const bw = Math.max(1, screen.w - margin.left - margin.right);
  const bh = Math.max(1, screen.h - margin.top - margin.bottom);
  const scale = Math.min(
    bw / Math.max(world.w, 1e-9),
    bh / Math.max(world.h, 1e-9),
  );
  return {
    scale,
    x: margin.left + (bw - world.w * scale) / 2,
    y: margin.top + (bh - world.h * scale) / 2,
  };
}
