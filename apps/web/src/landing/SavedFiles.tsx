import { useCallback, useEffect, useState } from "react";
import { clearSaved, pruneSaved, savedSizes } from "../app/fileCache";
import { humanSize, type GalleryEntry } from "./Gallery";

export interface SavedState {
  sizes: ReadonlyMap<string, number>;
  total: number;
  clear(): Promise<void>;
}

/**
 * Which example files are saved in this browser. Once the index is known, saved files it no
 * longer lists are deleted (a republished file has a new sha256).
 */
export function useSavedFiles(entries: GalleryEntry[] | null): SavedState {
  const [sizes, setSizes] = useState<ReadonlyMap<string, number>>(new Map());
  useEffect(() => {
    // An empty or failed index must not wipe the saved files.
    if (!entries || entries.length === 0) return;
    let live = true;
    const listed = new Set<string>();
    for (const e of entries) {
      if (e.sha256) listed.add(e.sha256);
      if (e.map_sha256) listed.add(e.map_sha256);
    }
    void (async () => {
      await pruneSaved(listed);
      const next = await savedSizes();
      if (live) setSizes(next);
    })();
    return () => {
      live = false;
    };
  }, [entries]);
  const clear = useCallback(async () => {
    await clearSaved();
    setSizes(new Map());
  }, []);
  let total = 0;
  for (const n of sizes.values()) total += n;
  return { sizes, total, clear };
}

/** The one control that deletes every saved file. Hidden when nothing is saved. */
export function SavedFiles({ saved }: { saved: SavedState }) {
  if (saved.sizes.size === 0) return null;
  return (
    <p className="saved-files">
      <button
        type="button"
        className="btn small"
        onClick={() => void saved.clear()}
      >
        {`Clear saved recordings (${humanSize(saved.total)})`}
      </button>
    </p>
  );
}
