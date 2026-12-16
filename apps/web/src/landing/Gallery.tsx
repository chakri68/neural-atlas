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
}

const SAFE_FILE = /^[A-Za-z0-9][\w.-]*\.natlas$/;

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
export function resolveEntryUrl(base: string, file: string): string | null {
  if (!SAFE_FILE.test(file)) return null;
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

export interface GalleryProps {
  entries: GalleryEntry[];
  onOpen(src: { url: string; name: string; note: string }): void;
}

export function entryUrl(e: GalleryEntry): string | null {
  return resolveEntryUrl(
    e.provenance === "synthetic" ? "./examples/" : EXAMPLES_BASE,
    e.file,
  );
}

export function Gallery({ entries, onOpen }: GalleryProps) {
  return (
    <div className="gallery">
      {entries.map((e) => {
        const url = entryUrl(e);
        return (
          <button
            key={e.id}
            type="button"
            className="card gallery-card"
            disabled={url === null}
            onClick={() =>
              url && onOpen({ url, name: e.file, note: e.license_note })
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

/** Loads `examples/index.json` from this site; entries with unsafe file names are dropped. */
export function useGalleryIndex(): GalleryEntry[] | null {
  const [entries, setEntries] = useState<GalleryEntry[] | null>(null);
  useEffect(() => {
    const ctl = new AbortController();
    fetch("./examples/index.json", { signal: ctl.signal })
      .then((r) => (r.ok ? r.json() : []))
      .then((j: unknown) =>
        setEntries(
          Array.isArray(j)
            ? j.filter(isEntry).filter((e) => entryUrl(e) !== null)
            : [],
        ),
      )
      .catch(() => !ctl.signal.aborted && setEntries([]));
    return () => ctl.abort();
  }, []);
  return entries;
}
