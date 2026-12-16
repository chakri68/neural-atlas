/** GPU texture LRU (spec §13: <= 128 MiB). Generic over the texture type so tests inject a fake. */

export interface TileImage {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
}

export interface Destroyable {
  destroy(): void;
}

export const TEXTURE_BUDGET = 128 * 1024 * 1024;

interface Entry<T> {
  tex: T;
  bytes: number;
}

export class TextureCache<
  T extends Destroyable,
  I extends TileImage = TileImage,
> {
  private readonly map = new Map<string, Entry<T>>();
  private pinned = new Set<string>();
  private total = 0;

  constructor(
    private readonly factory: (img: I) => T,
    readonly budget = TEXTURE_BUDGET,
  ) {}

  get live(): number {
    return this.map.size;
  }

  get bytes(): number {
    return this.total;
  }

  has(key: string): boolean {
    return this.map.has(key);
  }

  /** Returns the texture and marks it most recently used. */
  get(key: string): T | undefined {
    const e = this.map.get(key);
    if (!e) return undefined;
    this.map.delete(key);
    this.map.set(key, e);
    return e.tex;
  }

  put(key: string, img: I): T {
    this.delete(key);
    const tex = this.factory(img);
    const bytes = img.width * img.height * 4;
    this.map.set(key, { tex, bytes });
    this.total += bytes;
    // The texture just made is about to be shown, so it is never the one evicted.
    this.evict(key);
    return tex;
  }

  /** Keys in use by the scene; they are never evicted. Replaces the previous pin set. */
  pin(keys: Iterable<string>): void {
    this.pinned = new Set(keys);
    this.evict();
  }

  delete(key: string): void {
    const e = this.map.get(key);
    if (!e) return;
    this.map.delete(key);
    this.total -= e.bytes;
    e.tex.destroy();
  }

  destroyAll(): void {
    for (const e of this.map.values()) e.tex.destroy();
    this.map.clear();
    this.pinned.clear();
    this.total = 0;
  }

  private evict(keep?: string): void {
    if (this.total <= this.budget) return;
    for (const key of [...this.map.keys()]) {
      if (this.total <= this.budget) return;
      if (key !== keep && !this.pinned.has(key)) this.delete(key);
    }
  }
}
