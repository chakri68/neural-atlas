import { describe, expect, it } from "vitest";
import { rankOf } from "./rank";

describe("rankOf", () => {
  it("ranks by |x| descending, 1-based", () => {
    const row = Float32Array.from([1, -5, 3]);
    expect(rankOf(row, 1)).toEqual({ rank: 1, of: 3 });
    expect(rankOf(row, 2)).toEqual({ rank: 2, of: 3 });
    expect(rankOf(row, 0)).toEqual({ rank: 3, of: 3 });
  });
  it("ties share a rank; non-finite values are excluded from `of`", () => {
    const row = Float32Array.from([2, -2, NaN, Infinity, 1]);
    expect(rankOf(row, 0)).toEqual({ rank: 1, of: 3 });
    expect(rankOf(row, 1)).toEqual({ rank: 1, of: 3 });
    expect(rankOf(row, 4)).toEqual({ rank: 3, of: 3 });
    expect(rankOf(row, 2)).toEqual({ rank: 0, of: 3 });
  });
});
