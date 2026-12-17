/** Finding a map for the open recording: beside an example, or in the local lab. */
import { cachedFetch } from "../app/fileCache";
import { download, type MapSource } from "../app/session";
import { fetchMapBytes, listMaps, type MapSummary } from "../lab/api";
import { mapKind, matchMap, parseMap, type NatlasMap } from "./mapFile";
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
        b.mtime_ns - a.mtime_ns ||
        (a.file < b.file ? -1 : 1),
    );
}

/**
 * The best map in the lab that fits this recording. Candidates are tried best first and the first
 * that matches wins; when none matches, the best readable one (so the viewer can say why) or the
 * first read error is returned, and null when the lab has no map for this model.
 */
export async function fetchLabMap(
  summary: TraceSummary,
  signal: AbortSignal,
): Promise<NatlasMap | Error | null> {
  const kind = mapKind(summary);
  let misfit: NatlasMap | null = null;
  let failure: Error | null = null;
  for (const c of candidateMaps(await listMaps(), summary)) {
    const r = parseMap(await fetchMapBytes(c.file, signal));
    if (r instanceof Error) failure ??= r;
    else if (matchMap(r, summary, kind).ok) return r;
    else misfit ??= r;
  }
  return misfit ?? failure;
}
