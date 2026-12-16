import { describe, expect, it } from "vitest";
import { GRID_COLS, layoutGrid, poolOnce, poolTo, type Grid } from "./pool";

const grid = (
  cols: number,
  rows: number,
  vals: number[],
  empty?: number[],
): Grid => ({
  values: Float32Array.from(vals),
  empty: Uint8Array.from(empty ?? vals.map(() => 0)),
  cols,
  rows,
});

describe("layoutGrid", () => {
  it("width 48 gives 128x1 with cells 48..127 empty", () => {
    const g = layoutGrid(new Float32Array(48).fill(1));
    expect([g.cols, g.rows]).toEqual([GRID_COLS, 1]);
    expect(Array.from(g.empty.subarray(0, 48)).every((e) => e === 0)).toBe(
      true,
    );
    expect(Array.from(g.empty.subarray(48)).every((e) => e === 1)).toBe(true);
  });
  it("places unit i at (i % 128, floor(i / 128))", () => {
    const row = new Float32Array(300);
    row[129] = 7;
    const g = layoutGrid(row);
    expect(g.rows).toBe(3);
    expect(g.values[1 * 128 + 1]).toBe(7);
  });
});

describe("poolOnce", () => {
  it("takes max-|x| and keeps its sign", () => {
    const g = grid(4, 4, [1, -5, 0, 0, 2, 3, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0]);
    const p = poolOnce(g);
    expect([p.cols, p.rows]).toEqual([2, 2]);
    expect(p.values[0]).toBe(-5);
    expect(p.values[1]).toBe(4);
  });
  it("a non-finite element makes the pooled cell non-finite", () => {
    const g = grid(2, 2, [1, Infinity, 9, 2]);
    const p = poolOnce(g);
    expect(Number.isFinite(p.values[0]!)).toBe(false);
    expect(p.empty[0]).toBe(0);
  });
  it("ignores empty cells and propagates all-empty", () => {
    const g = grid(4, 2, [1, 99, 0, 0, 2, 99, 0, 0], [0, 1, 1, 1, 0, 1, 1, 1]);
    const p = poolOnce(g);
    expect(p.values[0]).toBe(2);
    expect(p.empty[0]).toBe(0);
    expect(p.empty[1]).toBe(1);
  });
  it("pools the 128x1 fixture layout, empties staying empty", () => {
    const p = poolTo(layoutGrid(new Float32Array(48).fill(-1)), 2);
    expect([p.cols, p.rows]).toEqual([32, 1]);
    expect(p.empty[11]).toBe(0);
    expect(p.empty[12]).toBe(1);
    expect(p.values[0]).toBe(-1);
  });
});
