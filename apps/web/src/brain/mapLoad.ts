/** Finding a map for the open recording: beside an example, or in the local lab. */
import { cachedFetch } from "../app/fileCache";
import { download, type MapSource } from "../app/session";
import { fetchMapBytes, listMaps, type MapSummary } from "../lab/api";
import { parseMap, type NatlasMap } from "./mapFile";
import type { TraceSummary } from "../trace/provider";

async function bytesOf(blob: Blob): Promise<Uint8Array> {
  return new Uint8Array(await blob.arrayBuffer());
}

/** Fetches and validates an example's map; saved by sha256 like the recording. */
export async function fetchExampleMap(
  src: MapSource,
  signal: AbortSignal,
): Promise<NatlasMap | Error> {
  const get = () => download(src.url, signal, () => undefined);
  const blob = src.sha256
    ? (await cachedFetch(src.sha256, get)).blob
    : await get();
  return parseMap(await bytesOf(blob));
}

/** `<slug>-N.map.json` is the Nth re-map; a name with no number is the first. */
export function mapSerial(file: string): number {
  const m = /-(\d+)\.map\.json$/.exec(file);
  return m ? Number(m[1]) : 0;
}

/** Lab maps made for this recording's model, best first: reviewed, then newest. */
export function candidateMaps(
  maps: MapSummary[],
  summary: TraceSummary,
): MapSummary[] {
  const m = summary.manifest.model;
  return maps
    .filter(
      (x) =>
        x.model_id === m.checkpoint &&
        (x.revision ?? null) === (m.revision ?? null),
    )
    .sort(
      (a, b) =>
        Number(b.reviewed) - Number(a.reviewed) ||
        mapSerial(b.file) - mapSerial(a.file) ||
        (a.file < b.file ? -1 : 1),
    );
}

/** The best map in the lab for this recording, or null when there is none (or it is unreadable). */
export async function fetchLabMap(
  summary: TraceSummary,
  signal: AbortSignal,
): Promise<NatlasMap | Error | null> {
  const best = candidateMaps(await listMaps(), summary)[0];
  if (!best) return null;
  return parseMap(await fetchMapBytes(best.file, signal));
}
