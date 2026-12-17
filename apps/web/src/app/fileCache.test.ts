// @vitest-environment node
import { createHash } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CACHE_NAME } from "./fileCache";

// The module remembers that it already asked the browser to keep the files: load a fresh copy.
let cachedFetch: typeof import("./fileCache").cachedFetch;
let clearSaved: typeof import("./fileCache").clearSaved;
let pruneSaved: typeof import("./fileCache").pruneSaved;
let savedSizes: typeof import("./fileCache").savedSizes;

/** An in-memory CacheStorage: enough of the Cache API for these tests. */
class FakeCache {
  entries = new Map<string, Response>();
  throwOnPut: Error | null = null;
  async match(req: string | Request) {
    const r = this.entries.get(typeof req === "string" ? req : req.url);
    return r ? r.clone() : undefined;
  }
  async put(req: string | Request, res: Response) {
    if (this.throwOnPut) throw this.throwOnPut;
    this.entries.set(typeof req === "string" ? req : req.url, res);
  }
  async delete(req: string | Request) {
    return this.entries.delete(typeof req === "string" ? req : req.url);
  }
  async keys() {
    return [...this.entries.keys()].map((u) => new Request(u));
  }
}
class FakeStorage {
  caches = new Map<string, FakeCache>();
  async open(name: string) {
    let c = this.caches.get(name);
    if (!c) this.caches.set(name, (c = new FakeCache()));
    return c;
  }
  async delete(name: string) {
    return this.caches.delete(name);
  }
}

const bytes = (s: string) => new TextEncoder().encode(s);
const sha = (s: string) => createHash("sha256").update(s).digest("hex");
const blobOf = (s: string) => new Blob([bytes(s)]);
const text = (b: Blob) => new Response(b).text();

let storage: FakeStorage;
const cache = () => storage.caches.get(CACHE_NAME)!;
const persist = vi.fn(async () => true);

beforeEach(async () => {
  vi.resetModules();
  ({ cachedFetch, clearSaved, pruneSaved, savedSizes } =
    await import("./fileCache"));
  storage = new FakeStorage();
  persist.mockClear();
  vi.stubGlobal("caches", storage);
  vi.stubGlobal("navigator", { ...globalThis.navigator, storage: { persist } });
});
afterEach(() => vi.unstubAllGlobals());

describe("cachedFetch", () => {
  it("fetches, verifies and saves a file, then serves it with no network request", async () => {
    const download = vi.fn(async () => blobOf("hello"));
    const first = await cachedFetch(sha("hello"), download);
    expect(await text(first.blob)).toBe("hello");
    expect(first.fromCache).toBe(false);
    expect(download).toHaveBeenCalledTimes(1);
    expect(cache().entries.size).toBe(1);

    const second = await cachedFetch(sha("hello"), download);
    expect(second.fromCache).toBe(true);
    expect(await text(second.blob)).toBe("hello");
    expect(download).toHaveBeenCalledTimes(1);
  });

  it("asks the browser to keep the storage once, after the first save", async () => {
    await cachedFetch(sha("a"), async () => blobOf("a"));
    await cachedFetch(sha("b"), async () => blobOf("b"));
    expect(persist).toHaveBeenCalledTimes(1);
  });

  it("refetches when the saved bytes do not match their sha256, replacing the bad entry", async () => {
    const key = sha("good");
    await cachedFetch(key, async () => blobOf("good"));
    const url = [...cache().entries.keys()][0]!;
    cache().entries.set(url, new Response(bytes("tampered")));
    const download = vi.fn(async () => blobOf("good"));
    const r = await cachedFetch(key, download);
    expect(r.fromCache).toBe(false);
    expect(await text(r.blob)).toBe("good");
    expect(download).toHaveBeenCalledTimes(1);
    expect(await text(await cache().entries.get(url)!.clone().blob())).toBe(
      "good",
    );
  });

  it("does not save bytes that fail their sha256, but still returns them", async () => {
    const r = await cachedFetch(sha("expected"), async () => blobOf("other"));
    expect(await text(r.blob)).toBe("other");
    expect(cache().entries.size).toBe(0);
  });

  it("falls back to a plain fetch when the quota is exceeded", async () => {
    const c = await storage.open(CACHE_NAME);
    c.throwOnPut = new DOMException("full", "QuotaExceededError");
    const r = await cachedFetch(sha("x"), async () => blobOf("x"));
    expect(await text(r.blob)).toBe("x");
    expect(persist).not.toHaveBeenCalled();
  });

  it("falls back to a plain fetch when the Cache API is unavailable or throws", async () => {
    vi.stubGlobal("caches", undefined);
    const r = await cachedFetch(sha("x"), async () => blobOf("x"));
    expect(await text(r.blob)).toBe("x");
    vi.stubGlobal("caches", {
      open: async () => {
        throw new Error("private mode");
      },
    });
    const r2 = await cachedFetch(sha("y"), async () => blobOf("y"));
    expect(await text(r2.blob)).toBe("y");
  });

  it("does not hide a download failure", async () => {
    await expect(
      cachedFetch(sha("z"), async () => {
        throw new Error("offline");
      }),
    ).rejects.toThrow("offline");
  });
});

describe("saved files", () => {
  it("reports the size of each saved file, keyed by sha256", async () => {
    await cachedFetch(sha("hello"), async () => blobOf("hello"));
    await cachedFetch(sha("abc"), async () => blobOf("abc"));
    const sizes = await savedSizes();
    expect(sizes.get(sha("hello"))).toBe(5);
    expect(sizes.get(sha("abc"))).toBe(3);
    expect(sizes.size).toBe(2);
  });

  it("evicts entries whose sha256 is no longer listed", async () => {
    await cachedFetch(sha("keep"), async () => blobOf("keep"));
    await cachedFetch(sha("old"), async () => blobOf("old"));
    await pruneSaved(new Set([sha("keep")]));
    const sizes = await savedSizes();
    expect([...sizes.keys()]).toEqual([sha("keep")]);
  });

  it("clears everything", async () => {
    await cachedFetch(sha("a"), async () => blobOf("a"));
    await clearSaved();
    expect((await savedSizes()).size).toBe(0);
  });

  it("reports nothing when the Cache API is unavailable", async () => {
    vi.stubGlobal("caches", undefined);
    expect((await savedSizes()).size).toBe(0);
    await expect(clearSaved()).resolves.toBeUndefined();
    await expect(pruneSaved(new Set())).resolves.toBeUndefined();
  });
});
