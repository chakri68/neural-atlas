import { afterEach, describe, expect, it, vi } from "vitest";
import { createSseParser, streamEvents, type LabEvent } from "./sse";

const enc = new TextEncoder();
const STREAM =
  ': keepalive\n\nid: 1\nevent: phase\ndata: {"state":"queued"}\n\n' +
  'id: 2\nevent: token\ndata: {"position":0,"piece":"Hé","token_id":5,"phase":"generated"}\n\n' +
  'id: 3\r\nevent: progress\r\ndata: {"done":1,\r\ndata: "total":9}\r\n\r\n' +
  'id: 4\nevent: complete\ndata: {"file":"a.natlas","size_bytes":3,"n_tokens":1,"stop_reason":"eos"}\n\n';

function parseAll(chunks: Uint8Array[]): unknown[] {
  const out: unknown[] = [];
  const p = createSseParser((e) => out.push(e));
  for (const c of chunks) p.push(c);
  p.end();
  return out;
}

describe("SSE parser", () => {
  const bytes = enc.encode(STREAM);
  const whole = parseAll([bytes]);
  it("parses ids, types and JSON data, skipping comments", () => {
    expect(whole).toHaveLength(4);
    expect(whole[1]).toMatchObject({ id: "2", type: "token" });
    expect(JSON.parse((whole[2] as { data: string }).data)).toEqual({
      done: 1,
      total: 9,
    });
  });
  it("is identical at every split point, including inside UTF-8 characters", () => {
    for (let i = 0; i <= bytes.length; i++) {
      expect(parseAll([bytes.slice(0, i), bytes.slice(i)])).toEqual(whole);
    }
  });
  it("is identical when fed one byte at a time", () => {
    expect(parseAll(Array.from(bytes, (b) => new Uint8Array([b])))).toEqual(
      whole,
    );
  });
});

function sseResponse(chunks: string[], failAfter = false): Response {
  let i = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(ctl) {
      if (i < chunks.length) ctl.enqueue(enc.encode(chunks[i++]));
      else if (failAfter) ctl.error(new TypeError("network"));
      else ctl.close();
    },
  });
  return new Response(body, { status: 200 });
}
const ev = (id: number, type: string, data: unknown) =>
  `id: ${id}\nevent: ${type}\ndata: ${JSON.stringify(data)}\n\n`;

describe("streamEvents", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    document.head.innerHTML = "";
  });

  it("reconnects with Last-Event-ID after an error, with no duplicates", async () => {
    document.head.innerHTML = '<meta name="na-lab" content="TOK">';
    const calls: { url: string; headers: Record<string, string> }[] = [];
    const first = [1, 2, 3, 4, 5].map((n) =>
      ev(n, "token", { position: n, piece: `p${n}`, phase: "generated" }),
    );
    const second = [
      // The server replays from after 5; a stray replayed 5 must still be dropped.
      ev(5, "token", { position: 5, piece: "p5", phase: "generated" }),
      ev(6, "token", { position: 6, piece: "p6", phase: "generated" }),
      ev(7, "complete", { file: "a.natlas" }),
    ];
    const queue = [sseResponse(first, true), sseResponse(second)];
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string, init: RequestInit) => {
        calls.push({ url, headers: init.headers as Record<string, string> });
        return Promise.resolve(queue.shift()!);
      }),
    );
    const got: LabEvent[] = [];
    const last = await streamEvents("run1", {
      onEvent: (e) => got.push(e),
      baseDelayMs: 1,
    });
    expect(last).toBe(7);
    expect(got.map((e) => e.id)).toEqual([1, 2, 3, 4, 5, 6, 7]);
    expect(calls[0]!.url).toBe("./api/v1/runs/run1/events");
    expect(calls[0]!.headers["X-Neural-Atlas-Token"]).toBe("TOK");
    expect(calls[0]!.headers["Last-Event-ID"]).toBeUndefined();
    expect(calls[1]!.headers["Last-Event-ID"]).toBe("5");
  });

  it("gives up after 5 reconnects with the connection-lost error, then resumes", async () => {
    const fetchMock = vi.fn(() => Promise.reject(new TypeError("down")));
    vi.stubGlobal("fetch", fetchMock);
    await expect(
      streamEvents("r", { lastEventId: 3, onEvent: () => {}, baseDelayMs: 0 }),
    ).rejects.toMatchObject({
      error: "connection_lost",
      message: "Lost connection to the local runtime.",
    });
    expect(fetchMock).toHaveBeenCalledTimes(6);
    const headers = (
      fetchMock.mock.calls[0] as unknown as [string, RequestInit]
    )[1].headers as Record<string, string>;
    expect(headers["Last-Event-ID"]).toBe("3");
  });

  it("stops at a cancelled phase event", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() =>
        Promise.resolve(sseResponse([ev(1, "phase", { state: "cancelled" })])),
      ),
    );
    const got: LabEvent[] = [];
    expect(await streamEvents("r", { onEvent: (e) => got.push(e) })).toBe(1);
    expect(got).toHaveLength(1);
  });

  it("a non-numeric id neither bypasses the replay guard nor moves it", async () => {
    const queue = [
      sseResponse([
        'id: 1e1\nevent: warning\ndata: {"message":"w"}\n\n',
        'id:\nevent: warning\ndata: {"message":"x"}\n\n',
        ev(2, "token", { piece: "a" }),
        ev(3, "complete", { file: "f" }),
      ]),
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.resolve(queue.shift()!)),
    );
    const got: LabEvent[] = [];
    const last = await streamEvents("r", { onEvent: (e) => got.push(e) });
    expect(last).toBe(3);
    expect(got.map((e) => e.type)).toEqual([
      "warning",
      "warning",
      "token",
      "complete",
    ]);
  });
});
