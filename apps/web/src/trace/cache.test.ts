import { describe, expect, it } from "vitest";
import { ByteLru } from "./cache";

const mk = (budget: number) =>
  new ByteLru<string, Float32Array>(budget, (v) => v.byteLength);

describe("ByteLru", () => {
  it("evicts least recently used first and stays within budget", () => {
    const c = mk(40);
    c.set("a", new Float32Array(4));
    c.set("b", new Float32Array(4));
    c.get("a");
    c.set("c", new Float32Array(4));
    expect(c.bytes).toBeLessThanOrEqual(40);
    expect(c.has("b")).toBe(false);
    expect(c.has("a")).toBe(true);
    expect(c.has("c")).toBe(true);
  });
  it("evicts several entries when one big entry arrives", () => {
    const c = mk(40);
    for (const k of ["a", "b", "c"]) c.set(k, new Float32Array(3));
    c.set("d", new Float32Array(9));
    expect(c.bytes).toBeLessThanOrEqual(40);
    expect([c.has("a"), c.has("b"), c.has("c"), c.has("d")]).toEqual([
      false,
      false,
      false,
      true,
    ]);
  });
  it("replacing a key does not double count; oversize entries are dropped", () => {
    const c = mk(40);
    c.set("a", new Float32Array(4));
    c.set("a", new Float32Array(5));
    expect(c.bytes).toBe(20);
    c.set("big", new Float32Array(11));
    expect(c.has("big")).toBe(false);
    expect(c.bytes).toBe(20);
  });
});
