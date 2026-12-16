/** Layout v1: unit i sits at (i % 128, floor(i / 128)). Max-|x| 2x2 pooling. */
export const GRID_COLS = 128;

export interface Grid {
  values: Float32Array;
  /** 1 = empty cell (never data), 0 = data. */
  empty: Uint8Array;
  cols: number;
  rows: number;
}

export function layoutGrid(row: Float32Array): Grid {
  const rows = Math.max(1, Math.ceil(row.length / GRID_COLS));
  const values = new Float32Array(GRID_COLS * rows);
  const empty = new Uint8Array(GRID_COLS * rows).fill(1);
  values.set(row);
  empty.fill(0, 0, row.length);
  return { values, empty, cols: GRID_COLS, rows };
}

/** One 2x2 max-|x| pooling step. The pooled cell keeps the sign of its max element. */
export function poolOnce(g: Grid): Grid {
  const cols = Math.ceil(g.cols / 2);
  const rows = Math.ceil(g.rows / 2);
  const values = new Float32Array(cols * rows);
  const empty = new Uint8Array(cols * rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      let best = 0;
      let bestAbs = -1;
      let any = false;
      let nonFinite = false;
      for (let dr = 0; dr < 2; dr++) {
        for (let dc = 0; dc < 2; dc++) {
          const rr = r * 2 + dr;
          const cc = c * 2 + dc;
          if (rr >= g.rows || cc >= g.cols) continue;
          const i = rr * g.cols + cc;
          if (g.empty[i]) continue;
          any = true;
          const v = g.values[i]!;
          if (!Number.isFinite(v)) {
            nonFinite = true;
          } else if (Math.abs(v) > bestAbs) {
            bestAbs = Math.abs(v);
            best = v;
          }
        }
      }
      const o = r * cols + c;
      if (!any) empty[o] = 1;
      else values[o] = nonFinite ? NaN : best;
    }
  }
  return { values, empty, cols, rows };
}

export function poolTo(g: Grid, level: number): Grid {
  let out = g;
  for (let k = 0; k < level; k++) out = poolOnce(out);
  return out;
}
