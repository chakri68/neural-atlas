import { describe, expect, it } from "vitest";
import { chooseLevel, idealLevel } from "./lod";

describe("idealLevel", () => {
  it("uses full resolution at >= 3 px and pools until a cell is >= 3 px", () => {
    expect(idealLevel(3)).toBe(0);
    expect(idealLevel(10)).toBe(0);
    expect(idealLevel(2.99)).toBe(1);
    expect(idealLevel(1.5)).toBe(1);
    expect(idealLevel(1.49)).toBe(2);
    expect(idealLevel(0.75)).toBe(2);
    expect(idealLevel(0.01)).toBe(7);
  });
});

describe("chooseLevel", () => {
  it("leaves L3 only below 3 px - 20%", () => {
    expect(chooseLevel(2.9, 0)).toBe(0);
    expect(chooseLevel(2.41, 0)).toBe(0);
    expect(chooseLevel(2.39, 0)).toBe(1);
  });

  it("returns to L3 only above 3 px + 20%", () => {
    expect(chooseLevel(3.1, 1)).toBe(1);
    expect(chooseLevel(3.59, 1)).toBe(1);
    expect(chooseLevel(3.61, 1)).toBe(0);
  });

  it("does not flap when the projected size oscillates around the boundary", () => {
    let level = 0;
    const seen = new Set<number>();
    for (let i = 0; i < 50; i++) {
      level = chooseLevel(i % 2 ? 2.8 : 3.2, level);
      seen.add(level);
    }
    expect([...seen]).toEqual([0]);
    level = 1;
    seen.clear();
    for (let i = 0; i < 50; i++) {
      level = chooseLevel(i % 2 ? 2.8 : 3.2, level);
      seen.add(level);
    }
    expect([...seen]).toEqual([1]);
  });

  it("jumps several levels at once on a large zoom", () => {
    expect(chooseLevel(0.2, 0)).toBe(4);
    expect(chooseLevel(20, 5)).toBe(0);
  });

  it("clamps to the maximum level", () => {
    expect(chooseLevel(0.0001, 0)).toBe(7);
    expect(chooseLevel(0.0001, 0, 3)).toBe(3);
  });
});
