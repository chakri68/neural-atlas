// @vitest-environment node
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createHandlers } from "./handlers";
import { ArchiveTraceProvider } from "./provider";
import { serve } from "./rpc";
import { blobOf, fixture } from "./testing/zip";

const expected = JSON.parse(
  readFileSync(
    new URL("../../../../examples/fixtures/expected.json", import.meta.url),
    "utf8",
  ),
);

function inProcess() {
  return new ArchiveTraceProvider(() => {
    const { port1, port2 } = new MessageChannel();
    serve(port2, createHandlers());
    return {
      port: port1,
      terminate: () => {
        port1.close();
        port2.close();
      },
    };
  });
}

const KIND = "mlp.intermediate";
const tile = (position: number, extra = {}) => ({
  kind: KIND,
  layer: 0,
  position,
  level: 0,
  transform: "symlog" as const,
  palette: "sequential" as const,
  scaleMode: "layer" as const,
  ...extra,
});

async function opened(name = "tiny-valid.natlas") {
  const p = inProcess();
  const summary = await p.open(blobOf(fixture(name)), name);
  return { p, summary };
}

describe("ArchiveTraceProvider", () => {
  it("opens and summarises", async () => {
    const { p, summary } = await opened();
    expect(summary.tokens).toHaveLength(14);
    expect(summary.coverage).toEqual({
      kinds: [KIND],
      recordedPositions: 13,
      metrics: ["abs", "signed"],
    });
    p.close();
  });

  it("getActivation returns the headline max with rank 1", async () => {
    const { p } = await opened();
    const m = expected.stats_headline.layer0_max;
    const a = await p.getActivation({
      kind: KIND,
      layer: 0,
      position: m.position,
      unit: m.unit,
    });
    expect(a).toMatchObject({ value: m.value, rank: 1, of: 48 });
    p.close();
  });

  it("the unrecorded last position is notRecorded", async () => {
    const { p } = await opened();
    expect(
      await p.getActivation({ kind: KIND, layer: 0, position: 13, unit: 0 }),
    ).toEqual({ notRecorded: true });
    const t = await p.getUnitTile(tile(13));
    expect(t.recorded).toBe(false);
    expect(t.rgba.every((b) => b === 0)).toBe(true);
    p.close();
  });

  it("getUnitHistory has one entry per token and a final null", async () => {
    const { p } = await opened();
    const h = await p.getUnitHistory({ kind: KIND, layer: 0, unit: 28 });
    expect(h.values).toHaveLength(14);
    expect(h.values[13]).toBeNull();
    expect(h.values[0]).toBe(expected.stats_headline.layer0_max.value);
    p.close();
  });

  it("unit tiles: 128x1 at level 0 with transparent trailing cells; pooled levels", async () => {
    const { p } = await opened();
    const t = await p.getUnitTile(tile(0));
    expect([t.width, t.height, t.rgba.length]).toEqual([128, 1, 128 * 4]);
    expect(t.recorded).toBe(true);
    expect(t.rgba[3]).toBe(255);
    expect(t.rgba[47 * 4 + 3]).toBe(255);
    expect(t.rgba[48 * 4 + 3]).toBe(0);
    expect(t.rgba[127 * 4 + 3]).toBe(0);
    const t2 = await p.getUnitTile(tile(0, { level: 2 }));
    expect([t2.width, t2.height]).toEqual([32, 1]);
    expect(t2.rgba[11 * 4 + 3]).toBe(255);
    expect(t2.rgba[12 * 4 + 3]).toBe(0);
    const s = await p.getUnitTile(
      tile(0, { scaleMode: "shared", palette: "diverging" }),
    );
    expect(s.width).toBe(128);
    p.close();
  });

  it("overview tile: positions x layers, last column transparent, template dimmed", async () => {
    const { p } = await opened();
    const o = await p.getOverviewTile({ kind: KIND, dim: true });
    expect([o.width, o.height, o.rgba.length]).toEqual([14, 3, 14 * 3 * 4]);
    const a = (l: number, c: number) => o.rgba[(l * 14 + c) * 4 + 3];
    expect(a(0, 13)).toBe(0);
    expect(a(0, 3)).toBe(255);
    expect(a(0, 1)).toBe(Math.round(255 * 0.35));
    const full = await p.getOverviewTile({ kind: KIND });
    expect(full.rgba[(0 * 14 + 1) * 4 + 3]).toBe(255);
    p.close();
  });

  it("a request whose signal aborts rejects with AbortError", async () => {
    const { p } = await opened();
    const ac = new AbortController();
    const r = p.getUnitTile(tile(0), ac.signal);
    ac.abort();
    await expect(r).rejects.toMatchObject({ name: "AbortError" });
    p.close();
  });

  it("bad checksum: only the damaged layer rejects, every time", async () => {
    const { p } = await opened("tiny-bad-checksum.natlas");
    const entry = "tensors/mlp/layer_000/chunk_000.safetensors";
    for (let i = 0; i < 2; i++) {
      await expect(p.getUnitTile(tile(0, { layer: 0 }))).rejects.toMatchObject({
        code: "damaged",
        entry,
      });
    }
    await expect(
      p.getActivation({ kind: KIND, layer: 0, position: 0, unit: 0 }),
    ).rejects.toMatchObject({ code: "damaged", entry });
    for (const layer of [1, 2]) {
      const t = await p.getUnitTile(tile(0, { layer }));
      expect(t.recorded).toBe(true);
    }
    await expect(p.verifyAll()).rejects.toMatchObject({ code: "damaged" });
    p.close();
  });

  it("overlapping opens: the newer recording wins even if the older finishes last", async () => {
    const h = createHandlers();
    const bytes = fixture("tiny-valid.natlas");
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    class SlowBlob extends Blob {
      override slice(s?: number, e?: number): Blob {
        const part = super.slice(s, e);
        return {
          arrayBuffer: async () => {
            await gate;
            return part.arrayBuffer();
          },
        } as Blob;
      }
    }
    const open = h.open as (a: {
      source: Blob;
      name: string;
    }) => Promise<unknown>;
    const first = open({
      source: new SlowBlob([bytes as BlobPart]),
      name: "a",
    });
    const second = await open({ source: blobOf(bytes), name: "b" });
    expect(second).toBeDefined();
    release();
    await expect(first).rejects.toMatchObject({ name: "AbortError" });
    const call = h.getActivation as (
      a: unknown,
      c: { signal: AbortSignal },
    ) => Promise<unknown>;
    // The newer archive is still the active one.
    expect(
      await call(
        { kind: KIND, layer: 0, position: 0, unit: 28 },
        { signal: new AbortController().signal },
      ),
    ).toMatchObject({ rank: 1 });
  });

  it("verifyAll reports progress", async () => {
    const { p } = await opened();
    const seen: number[] = [];
    await p.verifyAll((d, n) => seen.push(d, n));
    expect(seen.slice(-2)).toEqual([9, 9]);
    p.close();
  });

  it("calls reject after close()", async () => {
    const { p } = await opened();
    p.close();
    await expect(p.getUnitTile(tile(0))).rejects.toThrow(/closed/);
    await expect(p.verifyAll()).rejects.toThrow(/closed/);
  });

  it("an invalid file rejects open with NatlasError invalid", async () => {
    const p = inProcess();
    await expect(
      p.open(new Blob([new Uint8Array(100)]), "x"),
    ).rejects.toMatchObject({ code: "invalid" });
    p.close();
  });
});
