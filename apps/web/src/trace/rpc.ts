/** Typed request/response over a MessagePort-like channel, with transfer lists, progress and cancel. */
import { NatlasError, type NatlasErrorCode } from "./errors";

export interface RpcPort {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  addEventListener(
    type: "message",
    listener: (ev: { data: unknown }) => void,
  ): void;
  start?(): void;
}

interface Request {
  id: number;
  method: string;
  params: unknown;
}
interface Cancel {
  cancel: number;
}
interface Reply {
  id: number;
  ok?: boolean;
  result?: unknown;
  error?: WireError;
  progress?: unknown;
}
interface WireError {
  name: string;
  message: string;
  natlas?: {
    code: NatlasErrorCode;
    entry?: string;
    details: string[];
    formatVersion?: string;
  };
}

export interface RpcContext {
  signal: AbortSignal;
  progress(value: unknown): void;
}

export type Handler = (params: never, ctx: RpcContext) => unknown;

const TRANSFER = Symbol("transfer");
interface Transferred {
  [TRANSFER]: Transferable[];
  value: unknown;
}

/** Mark buffers to be transferred (not copied) with a handler's result. */
export function withTransfer<T>(value: T, buffers: Transferable[]): T {
  return { [TRANSFER]: buffers, value } as unknown as T;
}
const isTransferred = (r: unknown): r is Transferred =>
  typeof r === "object" && r !== null && TRANSFER in r;

function toWire(e: unknown): WireError {
  if (e instanceof NatlasError) {
    return {
      name: e.name,
      message: e.message,
      natlas: {
        code: e.code,
        details: e.details,
        ...(e.entry !== undefined && { entry: e.entry }),
        ...(e.formatVersion !== undefined && {
          formatVersion: e.formatVersion,
        }),
      },
    };
  }
  if (e instanceof Error) return { name: e.name, message: e.message };
  return { name: "Error", message: String(e) };
}

function fromWire(w: WireError): Error {
  if (w.natlas) {
    return new NatlasError(w.natlas.code, {
      details: w.natlas.details,
      ...(w.natlas.entry !== undefined && { entry: w.natlas.entry }),
      ...(w.natlas.formatVersion !== undefined && {
        formatVersion: w.natlas.formatVersion,
      }),
    });
  }
  const e = new Error(w.message);
  e.name = w.name;
  return e;
}

const abortError = () => new DOMException("Aborted", "AbortError");

/** Serve `handlers` on `port`. Handlers may be async and may throw. */
export function serve(port: RpcPort, handlers: Record<string, Handler>): void {
  const running = new Map<number, AbortController>();
  port.addEventListener("message", (ev) => {
    const msg = ev.data as Request | Cancel;
    if ("cancel" in msg) {
      running.get(msg.cancel)?.abort();
      return;
    }
    const { id, method, params } = msg;
    const ac = new AbortController();
    running.set(id, ac);
    const ctx: RpcContext = {
      signal: ac.signal,
      progress: (value) =>
        port.postMessage({ id, progress: value } satisfies Reply),
    };
    void (async () => {
      try {
        const h = Object.hasOwn(handlers, method)
          ? handlers[method]
          : undefined;
        if (!h) throw new Error(`unknown method: ${method}`);
        const out = await h(params as never, ctx);
        if (isTransferred(out)) {
          port.postMessage(
            { id, ok: true, result: out.value } satisfies Reply,
            out[TRANSFER],
          );
        } else {
          port.postMessage({ id, ok: true, result: out } satisfies Reply);
        }
      } catch (e) {
        if (!ac.signal.aborted)
          port.postMessage({ id, ok: false, error: toWire(e) } satisfies Reply);
      } finally {
        running.delete(id);
      }
    })();
  });
  port.start?.();
}

export interface CallOptions {
  signal?: AbortSignal | undefined;
  transfer?: Transferable[];
  onProgress?: (value: unknown) => void;
}

export class RpcClient {
  private nextId = 1;
  private closed = false;
  private readonly pending = new Map<
    number,
    {
      resolve: (v: never) => void;
      reject: (e: unknown) => void;
      onProgress: ((v: unknown) => void) | undefined;
    }
  >();

  constructor(private readonly port: RpcPort) {
    port.addEventListener("message", (ev) => {
      const r = ev.data as Reply;
      const p = this.pending.get(r.id);
      if (!p) return;
      if ("progress" in r) {
        p.onProgress?.(r.progress);
        return;
      }
      this.pending.delete(r.id);
      if (r.ok) p.resolve(r.result as never);
      else p.reject(fromWire(r.error!));
    });
    port.start?.();
  }

  call<T>(method: string, params: unknown, opts: CallOptions = {}): Promise<T> {
    if (this.closed)
      return Promise.reject(new Error("TraceProvider is closed"));
    const { signal } = opts;
    if (signal?.aborted) return Promise.reject(abortError());
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      const onAbort = () => {
        if (!this.pending.delete(id)) return;
        this.port.postMessage({ cancel: id } satisfies Cancel);
        reject(abortError());
      };
      this.pending.set(id, {
        resolve: (v) => {
          signal?.removeEventListener("abort", onAbort);
          resolve(v as T);
        },
        reject: (e) => {
          signal?.removeEventListener("abort", onAbort);
          reject(e);
        },
        onProgress: opts.onProgress,
      });
      signal?.addEventListener("abort", onAbort, { once: true });
      this.port.postMessage(
        { id, method, params } satisfies Request,
        opts.transfer ?? [],
      );
    });
  }

  /** Reject every pending call and refuse new ones. */
  close(): void {
    this.closed = true;
    const err = new Error("TraceProvider is closed");
    for (const p of this.pending.values()) p.reject(err);
    this.pending.clear();
  }
}
