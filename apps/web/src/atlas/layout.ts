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
  /** Units per layer. */
  width: number;
  cols: number;
  rows: number;
  gutter: number;
  gap: number;
  worldWidth: number;
  worldHeight: number;
}

export interface OverviewLayout {
  view: "overview";
  layers: number;
  positions: number;
  worldWidth: number;
  worldHeight: number;
}

export type AtlasLayout = UnitsLayout | OverviewLayout;

export function unitsLayout(layers: number, width: number): UnitsLayout {
  const rows = Math.max(1, Math.ceil(width / GRID_COLS));
  return {
    view: "units",
    layers,
    width,
    cols: GRID_COLS,
    rows,
    gutter: GUTTER,
    gap: LAYER_GAP,
    worldWidth: GUTTER + GRID_COLS,
    worldHeight: Math.max(0, layers * (rows + LAYER_GAP) - LAYER_GAP),
  };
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
  layer * (L.rows + L.gap);

/** The full grid rectangle of a layer (cols x rows), where its tile sprite goes. */
export const layerRect = (L: UnitsLayout, layer: number): Rect => ({
  x: L.gutter,
  y: layerTop(L, layer),
  w: L.cols,
  h: L.rows,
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
  const stride = L.rows + L.gap;
  const layer = Math.floor(ry / stride);
  const row = ry - layer * stride;
  if (layer >= L.layers || row >= L.rows) return null;
  const unit = row * L.cols + cx;
  return unit < L.width ? { layer, unit } : null;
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
  const full = Math.floor(L.width / L.cols);
  const rest = L.width % L.cols;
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
