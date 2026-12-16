import { describe, expect, it } from "vitest";
import { TextureCache, type TileImage } from "./textures";

class FakeTexture {
  destroyed = false;
  constructor(readonly img: TileImage) {}
  destroy() {
    this.destroyed = true;
  }
}

const img = (w: number, h: number): TileImage => ({
  width: w,
  height: h,
  rgba: new Uint8ClampedArray(w * h * 4),
});

describe("TextureCache", () => {
  it("creates textures through the injected factory and reuses them", () => {
    const made: FakeTexture[] = [];
    const c = new TextureCache((i) => {
      const t = new FakeTexture(i);
      made.push(t);
      return t;
    }, 1000);
    const t = c.put("a", img(2, 2));
    expect(c.get("a")).toBe(t);
    expect(c.live).toBe(1);
    expect(c.bytes).toBe(16);
    expect(made).toHaveLength(1);
  });

  it("destroys the least recently used texture on eviction", () => {
    const c = new TextureCache((i) => new FakeTexture(i), 48);
    const a = c.put("a", img(2, 2));
    const b = c.put("b", img(2, 2));
    c.get("a");
    const d = c.put("c", img(2, 2));
    expect(c.live).toBe(3);
    const e = c.put("d", img(2, 2));
    expect(b.destroyed).toBe(true);
    expect(a.destroyed).toBe(false);
    expect(d.destroyed).toBe(false);
    expect(e.destroyed).toBe(false);
    expect(c.get("b")).toBeUndefined();
    expect(c.live).toBe(3);
    expect(c.bytes).toBe(48);
  });

  it("never evicts pinned textures, even over budget", () => {
    const c = new TextureCache((i) => new FakeTexture(i), 16);
    const a = c.put("a", img(2, 2));
    c.pin(["a"]);
    const b = c.put("b", img(2, 2));
    expect(a.destroyed).toBe(false);
    expect(b.destroyed).toBe(false);
    c.pin(["b"]);
    c.put("c", img(1, 1));
    expect(a.destroyed).toBe(true);
    expect(c.live).toBe(2);
  });

  it("destroys the old texture when a key is replaced", () => {
    const c = new TextureCache((i) => new FakeTexture(i), 1000);
    const a = c.put("a", img(1, 1));
    c.put("a", img(1, 1));
    expect(a.destroyed).toBe(true);
    expect(c.live).toBe(1);
  });

  it("destroyAll destroys everything and leaves a live count of 0", () => {
    const made: FakeTexture[] = [];
    const c = new TextureCache((i) => {
      const t = new FakeTexture(i);
      made.push(t);
      return t;
    }, 1000);
    c.put("a", img(1, 1));
    c.put("b", img(3, 1));
    c.pin(["a"]);
    c.destroyAll();
    expect(c.live).toBe(0);
    expect(c.bytes).toBe(0);
    expect(made.every((t) => t.destroyed)).toBe(true);
  });

  it("defaults to a 128 MiB budget", () => {
    const c = new TextureCache((i) => new FakeTexture(i));
    expect(c.budget).toBe(128 * 1024 * 1024);
  });
});
