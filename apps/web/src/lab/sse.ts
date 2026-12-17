/**
 * `text/event-stream` over `fetch` (EventSource cannot send the token header), with a streaming
 * parser and reconnects that resume from the last event id.
 */
import { apiUrl, authHeaders, errorFrom, LabError } from "./api";

export interface RawEvent {
  id: string | null;
  type: string;
  data: string;
}
export interface LabEvent {
  id: number;
  type: string;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  data: any;
}

/** Incremental parser: feed bytes in any chunking; events are dispatched on blank lines. */
export function createSseParser(onEvent: (e: RawEvent) => void) {
  const decoder = new TextDecoder();
  let buf = "";
  let id: string | null = null;
  let type = "";
  let data: string[] = [];

  const line = (l: string) => {
    if (l === "") {
      if (data.length)
        onEvent({ id, type: type || "message", data: data.join("\n") });
      id = null;
      type = "";
      data = [];
      return;
    }
    if (l.startsWith(":")) return;
    const i = l.indexOf(":");
    const field = i < 0 ? l : l.slice(0, i);
    let value = i < 0 ? "" : l.slice(i + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "id") id = value;
    else if (field === "event") type = value;
    else if (field === "data") data.push(value);
  };

  const drain = (final: boolean) => {
    let start = 0;
    for (let i = 0; i < buf.length; i++) {
      const c = buf[i];
      if (c !== "\n" && c !== "\r") continue;
      // A trailing CR may be the first half of CRLF: wait for the next chunk.
      if (c === "\r" && i === buf.length - 1 && !final) break;
      line(buf.slice(start, i));
      if (c === "\r" && buf[i + 1] === "\n") i++;
      start = i + 1;
    }
    buf = buf.slice(start);
  };

  return {
    push(chunk: Uint8Array) {
      buf += decoder.decode(chunk, { stream: true });
      drain(false);
    },
    end() {
      buf += decoder.decode();
      drain(true);
      if (buf) line(buf);
      buf = "";
    },
  };
}

export interface StreamOptions {
  lastEventId?: number;
  signal?: AbortSignal;
  onEvent: (e: LabEvent) => void;
  /** Backoff is `baseDelayMs * 2 ** n`; 250 ms by default. */
  baseDelayMs?: number;
  maxRetries?: number;
}

const isTerminal = (e: LabEvent): boolean =>
  e.type === "complete" ||
  (e.type === "phase" &&
    (e.data?.state === "cancelled" || e.data?.state === "failed"));

const sleep = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve) => {
    const t = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(t);
        resolve();
      },
      { once: true },
    );
  });

export const LOST = "Lost connection to the local runtime.";

/**
 * Resolves with the last event id once a terminal event arrives (or the signal aborts).
 * Rejects with `LabError("connection_lost")` after the retries are used up, and with the server's
 * own error for a non-2xx answer.
 */
export async function streamEvents(
  runId: string,
  opts: StreamOptions,
): Promise<number> {
  const { signal, onEvent } = opts;
  const base = opts.baseDelayMs ?? 250;
  const maxRetries = opts.maxRetries ?? 5;
  let last = opts.lastEventId ?? 0;
  let failures = 0;
  let done = false;

  for (;;) {
    try {
      const res = await fetch(
        apiUrl(`/runs/${encodeURIComponent(runId)}/events`),
        {
          headers: {
            ...authHeaders(),
            Accept: "text/event-stream",
            ...(last > 0 ? { "Last-Event-ID": String(last) } : {}),
          },
          credentials: "same-origin",
          cache: "no-store",
          signal,
        },
      );
      if (!res.ok) throw await errorFrom(res);
      if (!res.body) throw new TypeError("no body");
      const reader = res.body.getReader();
      const parser = createSseParser((raw) => {
        if (done) return;
        // Only plain decimal ids count; anything else is dispatched but never moves `last`.
        const id =
          raw.id !== null && /^\d+$/.test(raw.id) ? Number(raw.id) : NaN;
        if (Number.isFinite(id)) {
          if (id <= last) return; // replayed
          last = id;
        }
        let data: unknown;
        try {
          data = JSON.parse(raw.data);
        } catch {
          return;
        }
        failures = 0;
        const e: LabEvent = {
          id: Number.isFinite(id) ? id : last,
          type: raw.type,
          data,
        };
        onEvent(e);
        if (isTerminal(e)) done = true;
      });
      for (;;) {
        const { done: eof, value } = await reader.read();
        if (eof) break;
        parser.push(value);
        if (done) {
          void reader.cancel().catch(() => {});
          return last;
        }
      }
      parser.end();
      if (done) return last;
      // The stream closed without a terminal event: treat it as a dropped connection.
    } catch (e) {
      if (signal?.aborted) return last;
      if (e instanceof LabError && e.error !== "network") throw e;
    }
    if (signal?.aborted) return last;
    if (failures >= maxRetries) throw new LabError("connection_lost", LOST);
    await sleep(base * 2 ** failures, signal);
    failures++;
  }
}
