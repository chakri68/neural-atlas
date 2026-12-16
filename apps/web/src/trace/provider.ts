import type {
  Activation,
  ActivationRequest,
  OverviewOptions,
  Tile,
  TraceSummary,
  UnitHistory,
  UnitRef,
  UnitTile,
  UnitTileRequest,
} from "./protocol";
import { RpcClient, type RpcPort } from "./rpc";

export type {
  Activation,
  ActivationRequest,
  OverviewOptions,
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
  verifyAll(onProgress?: (done: number, total: number) => void): Promise<void>;
  /** Terminates the worker and rejects pending calls. */
  close(): void;
}

export interface WorkerHandle {
  port: RpcPort;
  terminate(): void;
}

export const createBrowserWorker = (): WorkerHandle => {
  const w = new Worker(new URL("./worker.ts", import.meta.url), {
    type: "module",
  });
  return { port: w, terminate: () => w.terminate() };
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
    return this.rpc.call("open", { source, name });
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
    const r = await this.rpc.call<{
      values: Float32Array;
      recorded: Uint8Array;
    }>("getUnitHistory", req, { signal });
    return {
      values: Array.from(r.values, (v, p) => (r.recorded[p] ? v : null)),
    };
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
