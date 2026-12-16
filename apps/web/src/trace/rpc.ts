/** Typed request/response over a MessagePort-like channel, with transfer lists, progress and cancel. */
import { NatlasError, type NatlasErrorCode } from "./errors";

export interface RpcPort {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  addEventListener(
    type: "message" | "error" | "messageerror",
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
const closedError = () =>
  new DOMException("TraceProvider is closed", "AbortError");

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
  /** Rejects with a "worker" NatlasError if no reply arrives in time. */
  timeoutMs?: number;
}

export class RpcClient {
  private nextId = 1;
  private closed = false;
  private failure: Error | undefined;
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
    // A worker that cannot load or that crashes fires these; nothing would ever answer.
    const dead = () => this.fail(new NatlasError("worker"));
    port.addEventListener("error", dead);
    port.addEventListener("messageerror", dead);
    port.start?.();
  }

  private fail(err: Error): void {
    this.closed = true;
    this.failure = err;
    for (const p of [...this.pending.values()]) p.reject(err);
    this.pending.clear();
  }

  call<T>(method: string, params: unknown, opts: CallOptions = {}): Promise<T> {
    if (this.closed) return Promise.reject(this.failure ?? closedError());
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
      if (opts.timeoutMs !== undefined) {
        const t = setTimeout(() => {
          const p = this.pending.get(id);
          if (!p) return;
          this.pending.delete(id);
          this.port.postMessage({ cancel: id } satisfies Cancel);
          p.reject(new NatlasError("worker", { timedOut: true }));
        }, opts.timeoutMs);
        const p = this.pending.get(id)!;
        const { resolve: r0, reject: j0 } = p;
        p.resolve = (v) => (clearTimeout(t), r0(v));
        p.reject = (e) => (clearTimeout(t), j0(e));
      }
      this.port.postMessage(
        { id, method, params } satisfies Request,
        opts.transfer ?? [],
      );
    });
  }

  /** Reject every pending call and refuse new ones. */
  close(): void {
    this.closed = true;
    const err = closedError();
    for (const p of this.pending.values()) p.reject(err);
    this.pending.clear();
  }
}
