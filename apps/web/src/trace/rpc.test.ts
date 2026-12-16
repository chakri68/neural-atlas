// @vitest-environment node
import { describe, expect, it } from "vitest";
import { NatlasError, OPEN_TIMED_OUT } from "./errors";
import { RpcClient, serve, withTransfer } from "./rpc";

function pair() {
  const { port1, port2 } = new MessageChannel();
  const client = new RpcClient(port1);
  return { client, port2, close: () => (port1.close(), port2.close()) };
}

describe("rpc", () => {
  it("round-trips calls and rejects unknown methods", async () => {
    const { client, port2, close } = pair();
    serve(port2, { add: (p: { a: number; b: number }) => p.a + p.b });
    expect(await client.call("add", { a: 1, b: 2 })).toBe(3);
    await expect(client.call("nope", {})).rejects.toThrow(/unknown method/);
    close();
  });

  it("transfers buffers in responses", async () => {
    const { client, port2, close } = pair();
    let sent: ArrayBuffer | undefined;
    serve(port2, {
      buf: () => {
        const a = new Uint8Array([1, 2, 3]);
        sent = a.buffer;
        return withTransfer(a, [a.buffer]);
      },
    });
    const got = await client.call<Uint8Array>("buf", {});
    expect(Array.from(got)).toEqual([1, 2, 3]);
    expect(sent!.byteLength).toBe(0);
    close();
  });

  it("rebuilds NatlasError across the boundary", async () => {
    const { client, port2, close } = pair();
    serve(port2, {
      bad: () => {
        throw new NatlasError("damaged", { entry: "x/y" });
      },
    });
    const e = (await client
      .call("bad", {})
      .catch((x: unknown) => x)) as NatlasError;
    expect(e).toBeInstanceOf(NatlasError);
    expect(e).toMatchObject({ code: "damaged", entry: "x/y" });
    expect(e.userMessage).toContain("x/y");
    close();
  });

  it("abort rejects with AbortError and sends a cancel the handler sees", async () => {
    const { client, port2, close } = pair();
    let cancelled!: () => void;
    const seen = new Promise<void>((r) => (cancelled = r));
    serve(port2, {
      slow: (_p: unknown, ctx) =>
        new Promise(() => ctx.signal.addEventListener("abort", cancelled)),
    });
    const ac = new AbortController();
    const p = client.call("slow", {}, { signal: ac.signal });
    ac.abort();
    await expect(p).rejects.toMatchObject({ name: "AbortError" });
    await seen;
    await expect(
      client.call("slow", {}, { signal: ac.signal }),
    ).rejects.toMatchObject({ name: "AbortError" });
    close();
  });

  it("reports progress and rejects pending calls on close", async () => {
    const { client, port2, close } = pair();
    serve(port2, {
      work: async (_p: unknown, ctx) => {
        ctx.progress([1, 2]);
        return new Promise(() => {});
      },
    });
    const prog: unknown[] = [];
    const p = client.call("work", {}, { onProgress: (x) => prog.push(x) });
    await new Promise((r) => setTimeout(r, 20));
    expect(prog).toEqual([[1, 2]]);
    client.close();
    await expect(p).rejects.toThrow(/closed/);
    await expect(client.call("work", {})).rejects.toThrow(/closed/);
    close();
  });

  it("rejects pending and later calls when the worker errors", async () => {
    const listeners: Record<string, (e: { data: unknown }) => void> = {};
    const port = {
      postMessage() {},
      addEventListener(t: string, l: (e: { data: unknown }) => void) {
        listeners[t] = l;
      },
    };
    const client = new RpcClient(port);
    const pending = client.call("open", {});
    listeners["error"]!({ data: undefined });
    await expect(pending).rejects.toMatchObject({ code: "worker" });
    await expect(client.call("x", {})).rejects.toMatchObject({
      code: "worker",
    });
  });

  it("close rejects pending calls with an AbortError", async () => {
    const { client, close } = pair();
    const pending = client.call("never", {});
    client.close();
    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
    close();
  });

  it("times out a call with a worker error", async () => {
    const { client, close } = pair();
    await expect(
      client.call("never", {}, { timeoutMs: 20 }),
    ).rejects.toMatchObject({ code: "worker", message: OPEN_TIMED_OUT });
    close();
  });
});
