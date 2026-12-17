/**
 * Example recordings and maps fetched from this site are saved in the browser's Cache API
 * (no service worker), keyed by the sha256 that `examples/index.json` lists. A republished
 * file has a new sha256, so it can never be served stale. Local files and lab files never come
 * through here. Every failure (no Cache API, private mode, quota) degrades to a plain fetch.
 */
import { sha256 } from "../trace/sha256";

export const CACHE_NAME = "na-files-v1";

const PREFIX = "__saved/";
const SHA_RE = /^[0-9a-f]{64}$/;

const keyOf = (sha: string): string =>
  new URL(
    `./${PREFIX}${sha}`,
    globalThis.location?.href ?? "https://neural-atlas.invalid/",
  ).href;
const shaOfUrl = (url: string): string | null => {
  const i = url.lastIndexOf(PREFIX);
  const s = i < 0 ? "" : url.slice(i + PREFIX.length);
  return SHA_RE.test(s) ? s : null;
};

async function open(): Promise<Cache | null> {
  try {
    if (typeof caches === "undefined") return null;
    return await caches.open(CACHE_NAME);
  } catch {
    return null;
  }
}

async function digest(blob: Blob): Promise<string> {
  return sha256(new Uint8Array(await blob.arrayBuffer()));
}

let persistAsked = false;
/** After the first save, asks the browser once not to evict the files. A refusal changes nothing. */
function askToKeep(): void {
  if (persistAsked) return;
  persistAsked = true;
  try {
    void navigator.storage?.persist?.().catch(() => undefined);
  } catch {
    /* unavailable: nothing else changes */
  }
}

async function readSaved(cache: Cache, sha: string): Promise<Blob | null> {
  try {
    const hit = await cache.match(keyOf(sha));
    if (!hit) return null;
    const blob = await hit.blob();
    if ((await digest(blob)) === sha) return blob;
    await cache.delete(keyOf(sha));
  } catch {
    /* unreadable entry: fetch it again */
  }
  return null;
}

async function save(cache: Cache, sha: string, blob: Blob): Promise<boolean> {
  try {
    await cache.put(
      keyOf(sha),
      new Response(blob, {
        headers: {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(blob.size),
        },
      }),
    );
    askToKeep();
    return true;
  } catch {
    return false;
  }
}

/**
 * Serves `sha` from the saved copy when its bytes verify; otherwise runs `download`, and saves
 * the result if it verifies. Bytes that fail the checksum are returned but not saved (the
 * archive's own checksums still apply).
 */
export async function cachedFetch(
  sha: string,
  download: () => Promise<Blob>,
): Promise<{ blob: Blob; fromCache: boolean }> {
  const cache = SHA_RE.test(sha) ? await open() : null;
  if (cache) {
    const saved = await readSaved(cache, sha);
    if (saved) return { blob: saved, fromCache: true };
  }
  const blob = await download();
  if (cache) {
    try {
      if ((await digest(blob)) === sha) await save(cache, sha, blob);
    } catch {
      /* could not hash or save: the file is still opened */
    }
  }
  return { blob, fromCache: false };
}

/** Size in bytes of every saved file, keyed by sha256. Empty when the cache is unavailable. */
export async function savedSizes(): Promise<Map<string, number>> {
  const out = new Map<string, number>();
  const cache = await open();
  if (!cache) return out;
  try {
    for (const req of await cache.keys()) {
      const sha = shaOfUrl(req.url);
      if (!sha) continue;
      const res = await cache.match(req);
      const len = Number(res?.headers.get("content-length"));
      out.set(
        sha,
        Number.isFinite(len) && len >= 0
          ? len
          : ((await res?.blob())?.size ?? 0),
      );
    }
  } catch {
    /* report what was read */
  }
  return out;
}

/** Deletes every saved file whose sha256 is not in `listed`. */
export async function pruneSaved(listed: ReadonlySet<string>): Promise<void> {
  const cache = await open();
  if (!cache) return;
  try {
    for (const req of await cache.keys()) {
      const sha = shaOfUrl(req.url);
      if (!sha || !listed.has(sha)) await cache.delete(req);
    }
  } catch {
    /* leave what could not be removed */
  }
}

/** Removes every saved file. */
export async function clearSaved(): Promise<void> {
  try {
    if (typeof caches !== "undefined") await caches.delete(CACHE_NAME);
  } catch {
    /* nothing to clear */
  }
}
