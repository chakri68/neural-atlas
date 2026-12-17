import type {
  Activation,
  ActivationRequest,
  BrainLayout,
  BrainLayoutRequest,
  NeuronColours,
  NeuronColoursRequest,
  OverviewOptions,
  PartActivityRequest,
  Tile,
  TraceSummary,
  UnitHistory,
  UnitHistoryWire,
  UnitRef,
  UnitTile,
  UnitTileRequest,
} from "./protocol";
import { countWorker } from "../app/debug";
import workerUrl from "./worker.ts?worker&url";
import { RpcClient, type RpcPort } from "./rpc";

export type {
  Activation,
  ActivationRequest,
  BrainLayout,
  BrainLayoutRequest,
  NeuronColours,
  NeuronColoursRequest,
  OverviewOptions,
  PartActivityRequest,
  Tile,
  TraceSummary,
  UnitHistory,
  UnitRef,
  UnitTile,
  UnitTileRequest,
} from "./protocol";

/** The only way the UI reaches archive data. Everything runs in a worker. */
export interface TraceProvider {
  open(source: Blob, name: string): Promise<TraceSummary>;
  getUnitTile(req: UnitTileRequest, signal?: AbortSignal): Promise<UnitTile>;
  getOverviewTile(opts: OverviewOptions, signal?: AbortSignal): Promise<Tile>;
  getActivation(
    req: ActivationRequest,
    signal?: AbortSignal,
  ): Promise<Activation>;
  getUnitHistory(req: UnitRef, signal?: AbortSignal): Promise<UnitHistory>;
  getBrainLayout(
    req: BrainLayoutRequest,
    signal?: AbortSignal,
  ): Promise<BrainLayout>;
  getNeuronColours(
    req: NeuronColoursRequest,
    signal?: AbortSignal,
  ): Promise<NeuronColours>;
  /** Mean transformed value per part at a position; NaN for a part with no recorded members. */
  getPartActivity(
    req: PartActivityRequest,
    signal?: AbortSignal,
  ): Promise<Float32Array>;
  verifyAll(onProgress?: (done: number, total: number) => void): Promise<void>;
  /** Terminates the worker and rejects pending calls. */
  close(): void;
}

export interface WorkerHandle {
  port: RpcPort;
  terminate(): void;
}

export const OPEN_TIMEOUT_MS = 30_000;
const PREWARM_WAIT_MS = 3000;

let scriptBlobUrl: string | null = null;
let prewarm: Promise<boolean> | null = null;

function startPrewarm(): Promise<boolean> {
  const p = fetch(workerUrl, { credentials: "omit" })
    .then((r) => (r.ok ? r.blob() : null))
    .then((b) => {
      if (!b) return false;
      scriptBlobUrl = URL.createObjectURL(
        new Blob([b], { type: "text/javascript" }),
      );
      return true;
    })
    .catch(() => false);
  prewarm = p;
  return p;
}

/**
 * Fetches the worker script once, at page load, and keeps it as a blob: URL. Opening a
 * recording then needs no network, so a loaded page keeps working offline (spec 16). Production
 * only: the dev worker imports modules by relative URL and cannot run from a blob.
 */
export function prewarmWorker(): void {
  if (!import.meta.env.PROD || prewarm !== null) return;
  void startPrewarm();
}

/**
 * Waits (at most 3 s) for the prewarm. A failed prewarm is retried once per call before the
 * caller falls back to the network URL.
 */
export async function ensureWorkerScript(): Promise<void> {
  if (!import.meta.env.PROD || scriptBlobUrl !== null) return;
  let p = prewarm ?? startPrewarm();
  let ok = await Promise.race([
    p,
    new Promise<boolean>((r) => setTimeout(() => r(false), PREWARM_WAIT_MS)),
  ]);
  if (!ok && scriptBlobUrl === null) {
    // Failed (not merely slow): retry once.
    p = startPrewarm();
    ok = await Promise.race([
      p,
      new Promise<boolean>((r) => setTimeout(() => r(false), PREWARM_WAIT_MS)),
    ]);
  }
}

export const createBrowserWorker = (): WorkerHandle => {
  const w = new Worker(scriptBlobUrl ?? workerUrl, { type: "module" });
  countWorker(1);
  let ended = false;
  return {
    port: w,
    terminate: () => {
      w.terminate();
      if (!ended) {
        ended = true;
        countWorker(-1);
      }
    },
  };
};

export class ArchiveTraceProvider implements TraceProvider {
  private readonly handle: WorkerHandle;
  private readonly rpc: RpcClient;
  private closed = false;

  /** `factory` is injectable so tests can wire the handlers over a MessageChannel. */
  constructor(factory: () => WorkerHandle = createBrowserWorker) {
    this.handle = factory();
    this.rpc = new RpcClient(this.handle.port);
  }

  open(source: Blob, name: string): Promise<TraceSummary> {
    return this.rpc.call(
      "open",
      { source, name },
      { timeoutMs: OPEN_TIMEOUT_MS },
    );
  }

  getUnitTile(req: UnitTileRequest, signal?: AbortSignal): Promise<UnitTile> {
    return this.rpc.call("getUnitTile", req, { signal });
  }

  getOverviewTile(opts: OverviewOptions, signal?: AbortSignal): Promise<Tile> {
    return this.rpc.call("getOverviewTile", opts, { signal });
  }

  getActivation(
    req: ActivationRequest,
    signal?: AbortSignal,
  ): Promise<Activation> {
    return this.rpc.call("getActivation", req, { signal });
  }

  async getUnitHistory(
    req: UnitRef,
    signal?: AbortSignal,
  ): Promise<UnitHistory> {
    const r = await this.rpc.call<UnitHistoryWire>("getUnitHistory", req, {
      signal,
    });
    return {
      values: Array.from(r.values, (v, p) => (r.recorded[p] ? v : null)),
    };
  }

  getBrainLayout(
    req: BrainLayoutRequest,
    signal?: AbortSignal,
  ): Promise<BrainLayout> {
    return this.rpc.call("getBrainLayout", req, { signal });
  }

  getNeuronColours(
    req: NeuronColoursRequest,
    signal?: AbortSignal,
  ): Promise<NeuronColours> {
    return this.rpc.call("getNeuronColours", req, { signal });
  }

  getPartActivity(
    req: PartActivityRequest,
    signal?: AbortSignal,
  ): Promise<Float32Array> {
    return this.rpc.call("getPartActivity", req, { signal });
  }

  verifyAll(onProgress?: (done: number, total: number) => void): Promise<void> {
    return this.rpc.call(
      "verifyAll",
      {},
      {
        onProgress: (v) => {
          const [d, n] = v as [number, number];
          onProgress?.(d, n);
        },
      },
    );
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.rpc.close();
    this.handle.terminate();
  }
}
