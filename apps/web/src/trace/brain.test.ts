// @vitest-environment node
import { describe, expect, it } from "vitest";
import { contentDigest, createHandlers } from "./handlers";
import { ArchiveTraceProvider } from "./provider";
import { serve } from "./rpc";
import { blobOf, editJson, fixture, readZip, rewriteZip } from "./testing/zip";

const KIND = "mlp.intermediate";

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

async function opened(bytes = fixture("tiny-valid.natlas")) {
  const p = inProcess();
  const summary = await p.open(blobOf(bytes), "t.natlas");
  return { p, summary };
}

const colourReq = (position: number, extra = {}) => ({
  kind: KIND,
  position,
  transform: "symlog" as const,
  palette: "sequential" as const,
  scaleMode: "layer" as const,
  ...extra,
});

describe("getBrainLayout", () => {
  it("returns 2 x width coordinates inside the unit disc", async () => {
    const { p, summary } = await opened();
    const r = await p.getBrainLayout({ kind: KIND, layer: 0 });
    expect(r.layer).toBe(0);
    expect(r.xy).not.toBeNull();
    expect(r.xy!.length).toBe(2 * r.width);
    expect(r.width).toBe(summary.manifest.model.intermediate_size);
    for (let i = 0; i < r.width; i++)
      expect(r.xy![2 * i]! ** 2 + r.xy![2 * i + 1]! ** 2).toBeLessThan(
        1 + 1e-6,
      );
    p.close();
  });

  it("is deterministic across calls", async () => {
    const { p } = await opened();
    const a = await p.getBrainLayout({ kind: KIND, layer: 1 });
    const b = await p.getBrainLayout({ kind: KIND, layer: 1 });
    expect(Array.from(a.xy!)).toEqual(Array.from(b.xy!));
    p.close();
  });

  it("fewer than 2 recorded content positions: too-few-tokens", async () => {
    const src = fixture("tiny-valid.natlas");
    const tokens = readZip(src).find((e) => e.name === "tokens.json")!.data;
    const edited = rewriteZip(src, {
      replace: {
        "tokens.json": editJson(
          tokens,
          (t: { role: string; recorded: boolean }[]) =>
            t.map((x, i) => (i === 3 ? x : { ...x, role: "template" })),
        ),
      },
    });
    const { p } = await opened(edited);
    const r = await p.getBrainLayout({ kind: KIND, layer: 0 });
    expect(r).toMatchObject({ xy: null, reason: "too-few-tokens" });
    p.close();
  });

  it("a missing layer is not-recorded", async () => {
    const { p } = await opened();
    const r = await p.getBrainLayout({ kind: KIND, layer: 99 });
    expect(r).toMatchObject({ layer: 99, xy: null, reason: "not-recorded" });
    p.close();
  });

  it("an aborted signal rejects with AbortError", async () => {
    const { p } = await opened();
    const ac = new AbortController();
    const r = p.getBrainLayout({ kind: KIND, layer: 0 }, ac.signal);
    ac.abort();
    await expect(r).rejects.toMatchObject({ name: "AbortError" });
    p.close();
  });
});

describe("getNeuronColours", () => {
  for (const [scaleMode, palette] of [
    ["layer", "sequential"],
    ["shared", "diverging"],
  ] as const) {
    it(`matches getUnitTile level 0 in neuron order (${scaleMode}/${palette})`, async () => {
      const { p, summary } = await opened();
      const position = 4;
      const c = await p.getNeuronColours(
        colourReq(position, { scaleMode, palette }),
      );
      expect(c.position).toBe(position);
      expect(c.layers).toHaveLength(3);
      for (let layer = 0; layer < c.layers.length; layer++) {
        const t = await p.getUnitTile({
          kind: KIND,
          layer,
          position,
          level: 0,
          transform: "symlog",
          palette,
          scaleMode,
        });
        const L = c.layers[layer]!;
        expect(L.recorded).toBe(true);
        expect(L.width).toBe(summary.manifest.model.intermediate_size);
        const expectedRgba = new Uint8ClampedArray(L.width * 4);
        for (let i = 0; i < L.width; i++) {
          const col = i % 128;
          const row = Math.floor(i / 128);
          expectedRgba.set(
            t.rgba.subarray(
              (row * t.width + col) * 4,
              (row * t.width + col) * 4 + 4,
            ),
            i * 4,
          );
        }
        expect(Array.from(L.rgba)).toEqual(Array.from(expectedRgba));
      }
      p.close();
    });
  }

  it("dimTemplates matches getUnitTile dim on a template token", async () => {
    const { p } = await opened();
    const c = await p.getNeuronColours(colourReq(1, { dimTemplates: true }));
    const t = await p.getUnitTile({
      kind: KIND,
      layer: 0,
      position: 1,
      level: 0,
      transform: "symlog",
      palette: "sequential",
      scaleMode: "layer",
      dim: 0.35,
    });
    expect(c.layers[0]!.rgba[3]).toBe(Math.round(255 * 0.35));
    expect(Array.from(c.layers[0]!.rgba.subarray(0, 48 * 4))).toEqual(
      Array.from(t.rgba.subarray(0, 48 * 4)),
    );
    p.close();
  });

  it("an unrecorded position gives recorded: false", async () => {
    const { p } = await opened();
    const c = await p.getNeuronColours(colourReq(13));
    expect(c.layers.every((l) => !l.recorded)).toBe(true);
    expect(c.layers[0]!.rgba.every((b) => b === 0)).toBe(true);
    p.close();
  });
});

describe("summary digest", () => {
  it("is present, stable across opens, and tracks the checksums", async () => {
    const a = (await opened()).summary.digest;
    const b = (await opened()).summary.digest;
    expect(a).toMatch(/^[0-9a-f]{8,}$/);
    expect(b).toBe(a);
    expect(contentDigest({ "x.json": "11", "y.json": "22" })).toBe(
      contentDigest({ "y.json": "22", "x.json": "11" }),
    );
    expect(contentDigest({ "x.json": "11" })).not.toBe(
      contentDigest({ "x.json": "12" }),
    );
  });
});

describe("getPartActivity", () => {
  const req = (
    position: number,
    partOf: Uint8Array,
    parts: number,
    extra = {},
  ) => ({
    kind: KIND,
    position,
    transform: "linear" as const,
    partOf,
    parts,
    ...extra,
  });

  it("is the mean transformed value per part, NaN for a part with no members", async () => {
    const { p, summary } = await opened();
    const width = summary.manifest.model.intermediate_size;
    const position = 4;
    // Part 0: even neurons of layer 0; part 1: everything else; part 2: nobody.
    const partOf = new Uint8Array(3 * width);
    for (let i = 0; i < partOf.length; i++)
      partOf[i] = i < width && i % 2 === 0 ? 0 : 1;
    const sums = [0, 0];
    const counts = [0, 0];
    const layers = summary.stats.kinds[KIND]!.layers;
    for (let layer = 0; layer < 3; layer++) {
      const pct = layers.find((l) => l.layer === layer)!;
      const scale = (pct.percentiles_content ?? pct.percentiles_all)[6]!;
      for (let unit = 0; unit < width; unit++) {
        const a = await p.getActivation({ kind: KIND, layer, unit, position });
        if (!("value" in a)) throw new Error("not recorded");
        const part = partOf[layer * width + unit]!;
        sums[part]! += Math.min(Math.abs(a.value) / scale, 1);
        counts[part]!++;
      }
    }
    const r = await p.getPartActivity(req(position, partOf, 3));
    expect(r).toBeInstanceOf(Float32Array);
    expect(r).toHaveLength(3);
    expect(r[0]).toBeCloseTo(sums[0]! / counts[0]!, 4);
    expect(r[1]).toBeCloseTo(sums[1]! / counts[1]!, 4);
    expect(Number.isNaN(r[2]!)).toBe(true);
  });

  it("is NaN for a part whose members were not recorded at that position", async () => {
    const { p, summary } = await opened();
    const last = summary.tokens.length - 1;
    expect(summary.tokens[last]!.recorded).toBe(false);
    const partOf = new Uint8Array(3 * 48);
    const r = await p.getPartActivity(req(last, partOf, 1));
    expect(Number.isNaN(r[0]!)).toBe(true);
  });

  it("rejects a partOf that does not cover every neuron", async () => {
    const { p } = await opened();
    await expect(
      p.getPartActivity(req(4, new Uint8Array(10), 2)),
    ).rejects.toThrow();
  });

  it("is abortable", async () => {
    const { p } = await opened();
    const ac = new AbortController();
    const r = p.getPartActivity(req(4, new Uint8Array(3 * 48), 1), ac.signal);
    ac.abort();
    await expect(r).rejects.toMatchObject({ name: "AbortError" });
  });
});
