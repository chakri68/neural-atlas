import { useRef } from "react";
import { MAX_MAP_BYTES, parseMap, type NatlasMap } from "../brain/mapFile";

export interface LoadMapProps {
  onMap(map: NatlasMap): void;
  onStatus(status: string): void;
}

/** The Brain toolbar's "Load map…": reads a local `.map.json`, validates it, hands it on. */
export function LoadMap({ onMap, onStatus }: LoadMapProps) {
  const input = useRef<HTMLInputElement>(null);
  const read = async (file: File) => {
    if (file.size > MAX_MAP_BYTES) {
      onStatus("Could not read this map: the map file is too large");
      return;
    }
    let bytes: Uint8Array;
    try {
      bytes = new Uint8Array(await file.arrayBuffer());
    } catch {
      onStatus("Could not read this map: the file could not be read");
      return;
    }
    const r = parseMap(bytes);
    if (r instanceof Error) onStatus(`Could not read this map: ${r.message}`);
    else onMap(r);
  };
  return (
    <>
      <button
        type="button"
        className="chip"
        onClick={() => input.current?.click()}
      >
        Load map…
      </button>
      <input
        ref={input}
        data-map-input
        type="file"
        accept=".json,application/json"
        hidden
        aria-hidden="true"
        tabIndex={-1}
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = "";
          if (f) void read(f);
        }}
      />
    </>
  );
}
