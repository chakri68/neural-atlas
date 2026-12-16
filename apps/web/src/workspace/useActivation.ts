import { useEffect, useState } from "react";
import type { Activation, TraceProvider, UnitHistory } from "../trace/provider";

/** Latest async result for `key`; null while loading or when `skip`. Stale results are dropped. */
function useAsync<T>(
  load: ((signal: AbortSignal) => Promise<T>) | null,
  deps: unknown[],
): T | null {
  const [state, setState] = useState<{ deps: unknown[]; value: T } | null>(
    null,
  );
  useEffect(() => {
    if (!load) return;
    const ac = new AbortController();
    load(ac.signal).then(
      (value) => {
        if (!ac.signal.aborted) setState({ deps, value });
      },
      () => undefined,
    );
    return () => ac.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  const fresh =
    state &&
    state.deps.length === deps.length &&
    state.deps.every((d, i) => d === deps[i]);
  return load && fresh ? state.value : null;
}

export function useActivation(
  provider: TraceProvider,
  req: { kind: string; layer: number; unit: number; position: number } | null,
): Activation | null {
  return useAsync(
    req ? (signal) => provider.getActivation(req, signal) : null,
    [provider, req?.kind, req?.layer, req?.unit, req?.position],
  );
}

export function useUnitHistory(
  provider: TraceProvider,
  req: { kind: string; layer: number; unit: number } | null,
): UnitHistory | null {
  return useAsync(
    req ? (signal) => provider.getUnitHistory(req, signal) : null,
    [provider, req?.kind, req?.layer, req?.unit],
  );
}
