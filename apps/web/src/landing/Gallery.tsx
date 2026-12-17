import { useEffect, useState } from "react";

export interface GalleryEntry {
  id: string;
  title: string;
  /** Bare file name, resolved against the examples base. Never a URL. */
  file: string;
  model: string;
  checkpoint: string;
  revision: string | null;
  prompt_excerpt: string;
  tokens: number;
  size_bytes: number;
  provenance: "recorded" | "synthetic";
  license_note: string;
  /** Lowercase hex sha256 of the file: the key under which it is saved in the browser. */
  sha256?: string;
  /** Bare file name of the entry's map (`natlas-map`), served beside the recording. */
  map?: string;
  map_sha256?: string;
}

const SAFE_FILE = /^[A-Za-z0-9][\w.-]*\.natlas$/;
const SAFE_MAP = /^[A-Za-z0-9][\w.-]*\.map\.json$/;
const SHA_RE = /^[0-9a-f]{64}$/;

/**
 * Where real (non-bundled) recordings live; the bundled fixture always uses `./examples/`.
 * `VITE_EXAMPLES_BASE` must be a same-origin path prefix (for example `./examples/` or
 * `/neural-atlas/examples/`); a cross-origin base is refused by `resolveEntryUrl`, because the
 * CSP allows only `connect-src 'self'`.
 */
export const EXAMPLES_BASE: string =
  (import.meta.env.VITE_EXAMPLES_BASE as string | undefined) || "./examples/";

/**
 * Resolves a gallery file name against `base`. Returns null unless the file is a plain
 * `.natlas` name and the result is on this page's origin (defence against a tampered index).
 */
export function resolveEntryUrl(
  base: string,
  file: string,
  safe: RegExp = SAFE_FILE,
): string | null {
  if (!safe.test(file)) return null;
  try {
    const b = new URL(base, window.location.href);
    const u = new URL(file, b);
    if (b.origin !== window.location.origin) return null;
    if (u.origin !== window.location.origin) return null;
    return u.href;
  } catch {
    return null;
  }
}

export function humanSize(bytes: number): string {
  const mib = bytes / 1024 ** 2;
  if (mib >= 1) return `${mib.toFixed(1)} MiB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KiB`;
}

export interface GalleryOpen {
  url: string;
  name: string;
  note: string;
  sha256?: string;
  map?: { url: string; sha256: string | null };
}

export interface GalleryProps {
  entries: GalleryEntry[];
  /** Saved file sizes by sha256: cards of saved files say so. */
  saved?: ReadonlyMap<string, number>;
  onOpen(src: GalleryOpen): void;
}

function mapUrl(e: GalleryEntry): string | null {
  return e.map
    ? resolveEntryUrl(
        e.provenance === "synthetic" ? "./examples/" : EXAMPLES_BASE,
        e.map,
        SAFE_MAP,
      )
    : null;
}

export function entryUrl(e: GalleryEntry): string | null {
  return resolveEntryUrl(
    e.provenance === "synthetic" ? "./examples/" : EXAMPLES_BASE,
    e.file,
  );
}

export function Gallery({ entries, saved, onOpen }: GalleryProps) {
  return (
    <div className="gallery">
      {entries.map((e) => {
        const url = entryUrl(e);
        const mUrl = mapUrl(e);
        const savedSize = e.sha256 ? saved?.get(e.sha256) : undefined;
        return (
          <button
            key={e.id}
            type="button"
            className="card gallery-card"
            disabled={url === null}
            onClick={() =>
              url &&
              onOpen({
                url,
                name: e.file,
                note: e.license_note,
                ...(e.sha256 && { sha256: e.sha256 }),
                ...(mUrl && {
                  map: { url: mUrl, sha256: e.map_sha256 ?? null },
                }),
              })
            }
          >
            <div className="card-head">
              {e.provenance === "synthetic" ? (
                <span className="badge">SYNTHETIC</span>
              ) : null}
              <span className="muted small">{e.model}</span>
            </div>
            <div className="card-title">{e.title}</div>
            <div className="card-prompt">“{e.prompt_excerpt}”</div>
            <div className="chips">
              <span className="pill">MLP neurons</span>
            </div>
            <div className="license muted small">{e.license_note}</div>
            {savedSize !== undefined ? (
              <div className="saved muted small">{`Saved on this device · ${humanSize(savedSize)}`}</div>
            ) : null}
            <div className="card-foot">
              <span>{`${e.tokens} tokens`}</span>
              <span>{humanSize(e.size_bytes)}</span>
              <span className="accent">Open →</span>
            </div>
          </button>
        );
      })}
    </div>
  );
}

function isEntry(v: unknown): v is GalleryEntry {
  const e = v as Partial<GalleryEntry> | null;
  return (
    !!e &&
    typeof e.id === "string" &&
    typeof e.title === "string" &&
    typeof e.file === "string" &&
    typeof e.model === "string" &&
    typeof e.prompt_excerpt === "string" &&
    typeof e.tokens === "number" &&
    typeof e.size_bytes === "number" &&
    (e.provenance === "recorded" || e.provenance === "synthetic") &&
    typeof e.license_note === "string"
  );
}

/** Keeps the entries of a parsed index that are safe to show; optional fields are checked, not trusted. */
export function parseIndex(j: unknown): GalleryEntry[] {
  if (!Array.isArray(j)) return [];
  return j
    .filter(isEntry)
    .map((e) => {
      const { sha256, map, map_sha256, ...rest } = e;
      return {
        ...rest,
        ...(typeof sha256 === "string" && SHA_RE.test(sha256) && { sha256 }),
        ...(typeof map === "string" && SAFE_MAP.test(map) && { map }),
        ...(typeof map_sha256 === "string" &&
          SHA_RE.test(map_sha256) && { map_sha256 }),
      };
    })
    .filter((e) => entryUrl(e) !== null);
}

/** Loads `examples/index.json` from this site; entries with unsafe file names are dropped. */
export function useGalleryIndex(): GalleryEntry[] | null {
  const [entries, setEntries] = useState<GalleryEntry[] | null>(null);
  useEffect(() => {
    const ctl = new AbortController();
    fetch("./examples/index.json", { signal: ctl.signal })
      .then((r) => (r.ok ? r.json() : []))
      .then((j: unknown) => setEntries(parseIndex(j)))
      .catch(() => !ctl.signal.aborted && setEntries([]));
    return () => ctl.abort();
  }, []);
  return entries;
}
