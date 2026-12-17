/**
 * "Parts active now": the five parts with the highest mean activity at the
 * current token, from the worker's getPartActivity. Each step aborts the
 * previous request, and an answer is applied only if it is for the latest
 * (kind, position, transform, map), so playback never shows a stale token.
 */
import { useEffect, useRef, useState } from "react";
import type { Transform } from "../atlas/colour";
import type { TraceProvider } from "../trace/provider";
import { decodedNeurons, type NatlasMap } from "./mapFile";
import { partLabel, rankParts } from "./parts";

const TOP = 5;

export interface PartsActiveProps {
  provider: TraceProvider;
  map: NatlasMap;
  kind: string;
  position: number;
  transform: Transform;
  /** The part highlighted from this list, or null. */
  pinned: number | null;
  onPick(part: number): void;
}

/** A stable number per map object, so a swapped map is a new key. */
const mapKeys = new WeakMap<NatlasMap, number>();
let nextMapKey = 0;
function mapKey(map: NatlasMap): number {
  let k = mapKeys.get(map);
  if (k === undefined) {
    k = nextMapKey++;
    mapKeys.set(map, k);
  }
  return k;
}

const isAbort = (e: unknown): boolean =>
  (e as { name?: string } | null)?.name === "AbortError";

export function PartsActive(p: PartsActiveProps) {
  const { provider, map, kind, position, transform } = p;
  const [shown, setShown] = useState<{
    key: string;
    /** Null when the request failed. */
    ranked: { id: number; value: number }[] | null;
  } | null>(null);
  const latest = useRef("");
  const key = `${kind}|${position}|${transform}|${mapKey(map)}`;

  useEffect(() => {
    latest.current = key;
    const ctrl = new AbortController();
    provider
      .getPartActivity(
        {
          kind,
          position,
          transform,
          partOf: decodedNeurons(map).part,
          parts: map.parts.length,
        },
        ctrl.signal,
      )
      .then(
        (a) => {
          // Stale: a newer step (or another kind/map) asked since.
          if (ctrl.signal.aborted || latest.current !== key) return;
          setShown({
            key,
            ranked: rankParts(a, TOP).map((id) => ({ id, value: a[id]! })),
          });
        },
        (e: unknown) => {
          if (isAbort(e) || ctrl.signal.aborted || latest.current !== key)
            return;
          console.warn("part activity failed", e);
          setShown({ key, ranked: null });
        },
      );
    return () => ctrl.abort();
  }, [provider, map, kind, position, transform, key]);

  // Only results for the current token, kind, transform and map are ever shown.
  const current = shown?.key === key ? shown : null;
  const ranked = current?.ranked ?? [];
  return (
    <div className="brain-parts-active" data-testid="parts-active">
      <div className="brain-parts-title">Parts active now</div>
      <ol aria-label="Parts active now">
        {ranked.map(({ id, value }) => {
          const part = map.parts[id];
          if (!part) return null;
          const label = partLabel(part);
          return (
            <li key={id}>
              <button
                type="button"
                data-part={id}
                aria-pressed={p.pinned === id}
                title={label}
                onClick={() => p.onPick(id)}
              >
                <span className="brain-parts-name">{label}</span>
                <span className="brain-parts-bar" aria-hidden="true">
                  <span
                    style={{
                      // The same 0–1 transformed scale as brightness.
                      width: `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%`,
                    }}
                  />
                </span>
              </button>
            </li>
          );
        })}
      </ol>
      {current === null ? (
        <div className="muted">…</div>
      ) : current.ranked === null ? (
        <div className="muted">Not available at this token.</div>
      ) : null}
    </div>
  );
}
