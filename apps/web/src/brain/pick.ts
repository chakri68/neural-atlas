/**
 * CPU picking: project every point to CSS px with the renderer's viewProj,
 * then find the nearest one to the cursor through a 32-px bucket grid.
 */

import { NEAR } from "./camera";

const CELL = 32;
/** Points further than this off-canvas cannot be picked; they become NaN. */
const MARGIN = 64;
const MAX_CELLS = 1 << 22;
/** Near plane in clip w, with a hair of slack for float32 rounding. */
const NEAR_W = NEAR * (1 + 1e-4);

interface Grid {
  minX: number;
  minY: number;
  cols: number;
  rows: number;
  /** Start of each cell's run in `items`; length cols·rows + 1. */
  starts: Uint32Array;
  items: Uint32Array;
}

interface Projection {
  gen: number;
  w: number;
  h: number;
}

/** Projection generation and canvas size per screen buffer (projectAll). */
const projections = new WeakMap<Float32Array, Projection>();
const grids = new WeakMap<
  Float32Array,
  { gen: number; grid: Grid | null; cellOf: Int32Array }
>();

/**
 * Writes screen x, y (CSS px, y down) for each point into `out` (2 per point).
 * Points at or behind the near plane (clipped on the GPU too), or far
 * outside the canvas, are written as NaN.
 */
export function projectAll(
  positions: Float32Array,
  m: Float32Array,
  w: number,
  h: number,
  out: Float32Array,
): void {
  const n = Math.min(positions.length / 3, out.length / 2) | 0;
  const m0 = m[0]!,
    m1 = m[1]!,
    m3 = m[3]!;
  const m4 = m[4]!,
    m5 = m[5]!,
    m7 = m[7]!;
  const m8 = m[8]!,
    m9 = m[9]!,
    m11 = m[11]!;
  const m12 = m[12]!,
    m13 = m[13]!,
    m15 = m[15]!;
  const hw = w / 2;
  const hh = h / 2;
  for (let i = 0; i < n; i++) {
    const x = positions[i * 3]!;
    const y = positions[i * 3 + 1]!;
    const z = positions[i * 3 + 2]!;
    const cw = m3 * x + m7 * y + m11 * z + m15;
    // Clip w is the view depth; the GPU clips at the near plane, so match it.
    if (!(cw > NEAR_W)) {
      out[i * 2] = NaN;
      out[i * 2 + 1] = NaN;
      continue;
    }
    const sx = ((m0 * x + m4 * y + m8 * z + m12) / cw + 1) * hw;
    const sy = (1 - (m1 * x + m5 * y + m9 * z + m13) / cw) * hh;
    if (sx < -MARGIN || sx > w + MARGIN || sy < -MARGIN || sy > h + MARGIN) {
      out[i * 2] = NaN;
      out[i * 2 + 1] = NaN;
    } else {
      out[i * 2] = sx;
      out[i * 2 + 1] = sy;
    }
  }
  const prev = projections.get(out);
  projections.set(out, { gen: (prev?.gen ?? 0) + 1, w, h });
}

function buildGrid(
  screen: Float32Array,
  proj: Projection | undefined,
  cellOf: Int32Array,
): Grid | null {
  const n = (screen.length / 2) | 0;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  if (proj) {
    // projectAll already bounded every finite point to the padded canvas.
    minX = minY = -MARGIN;
    maxX = proj.w + MARGIN;
    maxY = proj.h + MARGIN;
  } else
    for (let i = 0; i < n; i++) {
      const x = screen[i * 2]!;
      const y = screen[i * 2 + 1]!;
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  if (minX === Infinity) return null;
  const cols = Math.floor((maxX - minX) / CELL) + 1;
  const rows = Math.floor((maxY - minY) / CELL) + 1;
  if (cols * rows > MAX_CELLS) return null;
  const cells = cols * rows;
  const starts = new Uint32Array(cells + 1);
  let count = 0;
  for (let i = 0; i < n; i++) {
    const x = screen[i * 2]!;
    const y = screen[i * 2 + 1]!;
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      cellOf[i] = -1;
      continue;
    }
    const c =
      Math.floor((y - minY) / CELL) * cols + Math.floor((x - minX) / CELL);
    cellOf[i] = c;
    starts[c + 1]!++;
    count++;
  }
  for (let c = 0; c < cells; c++) starts[c + 1]! += starts[c]!;
  const fill = starts.slice(0, cells);
  const items = new Uint32Array(count);
  for (let i = 0; i < n; i++) {
    const c = cellOf[i]!;
    if (c >= 0) items[fill[c]!++] = i;
  }
  return { minX, minY, cols, rows, starts, items };
}

function gridFor(screen: Float32Array): Grid | null {
  const proj = projections.get(screen);
  const gen = proj?.gen ?? 0;
  const cached = grids.get(screen);
  if (cached && cached.gen === gen && proj) return cached.grid;
  const n = (screen.length / 2) | 0;
  const cellOf =
    cached && cached.cellOf.length === n ? cached.cellOf : new Int32Array(n);
  const grid = buildGrid(screen, proj, cellOf);
  grids.set(screen, { gen, grid, cellOf });
  return grid;
}

function linearNearest(
  screen: Float32Array,
  x: number,
  y: number,
  maxPx: number,
): number {
  let best = -1;
  let bestD = maxPx * maxPx;
  const n = (screen.length / 2) | 0;
  for (let i = 0; i < n; i++) {
    const dx = screen[i * 2]! - x;
    const dy = screen[i * 2 + 1]! - y;
    const d = dx * dx + dy * dy;
    if (d <= bestD && (best < 0 || d < bestD)) {
      best = i;
      bestD = d;
    }
  }
  return best;
}

/**
 * Index of the projected point nearest to (x, y) within `maxPx`, or −1.
 * Ties go to the lower index. The bucket grid is built once per projection
 * (per projectAll call on `screen`) and reused across nearest() calls.
 */
export function nearest(
  screen: Float32Array,
  x: number,
  y: number,
  maxPx = 8,
): number {
  if (!Number.isFinite(x) || !Number.isFinite(y)) return -1;
  const grid = gridFor(screen);
  // No grid: nothing is pickable, or the spread is too wide for a grid.
  if (!grid) return linearNearest(screen, x, y, maxPx);
  const { minX, minY, cols, rows, starts, items } = grid;
  const c0 = Math.max(0, Math.floor((x - maxPx - minX) / CELL));
  const c1 = Math.min(cols - 1, Math.floor((x + maxPx - minX) / CELL));
  const r0 = Math.max(0, Math.floor((y - maxPx - minY) / CELL));
  const r1 = Math.min(rows - 1, Math.floor((y + maxPx - minY) / CELL));
  let best = -1;
  let bestD = maxPx * maxPx;
  for (let r = r0; r <= r1; r++) {
    for (let c = c0; c <= c1; c++) {
      const cell = r * cols + c;
      for (let k = starts[cell]!; k < starts[cell + 1]!; k++) {
        const i = items[k]!;
        const dx = screen[i * 2]! - x;
        const dy = screen[i * 2 + 1]! - y;
        const d = dx * dx + dy * dy;
        if (d < bestD || (d === bestD && (best < 0 || i < best))) {
          best = i;
          bestD = d;
        }
      }
    }
  }
  return best;
}
