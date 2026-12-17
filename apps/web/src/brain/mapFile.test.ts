// @vitest-environment node
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { fakeSummary } from "../workspace/testing";
import {
  decodedNeurons,
  MAP_MISMATCH_STATUS,
  matchMap,
  parseMap,
  type NatlasMap,
} from "./mapFile";

const text = readFileSync(
  new URL(
    "../../../../packages/trace-schema/test/fixtures/tiny.map.json",
    import.meta.url,
  ),
  "utf8",
);
const enc = (s: string) => new TextEncoder().encode(s);
const doc = (): Record<string, any> => JSON.parse(text);
const b64 = (bytes: Uint8Array) => Buffer.from(bytes).toString("base64");

function parsed(d: unknown): NatlasMap {
  const r = parseMap(enc(JSON.stringify(d)));
  if (r instanceof Error) throw r;
  return r;
}

describe("parseMap", () => {
  it("accepts the tiny fixture and decodes the neuron arrays", () => {
    const map = parsed(doc());
    expect(map.parts).toHaveLength(25);
    const n = decodedNeurons(map);
    expect(n.part).toHaveLength(144);
    expect(n.uv).toHaveLength(288);
    expect(n.confidence).toHaveLength(144);
    expect(Math.max(...n.part)).toBeLessThanOrEqual(24);
    expect(n.uv.every((v) => Number.isFinite(v) && Math.abs(v) <= 1)).toBe(
      true,
    );
    expect(n.confidence.every((v) => v >= 0 && v <= 1)).toBe(true);
  });

  const reject = (name: string, edit: (d: Record<string, any>) => void) =>
    it(`rejects ${name}`, () => {
      const d = doc();
      edit(d);
      expect(parseMap(enc(JSON.stringify(d)))).toBeInstanceOf(Error);
    });

  reject("a part array of the wrong length", (d) => {
    d.neurons.part = b64(new Uint8Array(143));
  });
  reject("a uv array of the wrong length", (d) => {
    d.neurons.uv = b64(new Uint8Array(100));
  });
  reject("a confidence array of the wrong length", (d) => {
    d.neurons.confidence = b64(new Uint8Array(145));
  });
  reject("a part id beyond the number of parts", (d) => {
    const p = new Uint8Array(144);
    p[7] = 25;
    d.neurons.part = b64(p);
  });
  reject("a uv value that is not finite or in range", (d) => {
    const uv = new Int16Array(288);
    uv[3] = -32768;
    d.neurons.uv = b64(new Uint8Array(uv.buffer));
  });
  reject("widths that disagree with the neuron arrays", (d) => {
    d.model.widths = [48, 48, 49];
  });
  reject("an absurd width before allocating anything", (d) => {
    d.model.widths = [2_000_000_000, 2_000_000_000];
  });
  reject("a wrong format", (d) => {
    d.format = "natlas";
  });
  reject("an extra field", (d) => {
    d.extra = 1;
  });
  reject("a part size that disagrees with the neurons", (d) => {
    d.parts[0].size += 1;
  });
  reject("a blocks histogram that disagrees with the neurons", (d) => {
    const b = d.parts.find((p: any) => p.size > 1).blocks;
    b[0] += 1;
    b[1] -= 1;
  });
  reject("a blocks histogram of the wrong length", (d) => {
    d.parts[0].blocks.push(0);
  });
  reject("parts that are not numbered in order", (d) => {
    d.parts[2].id = 9;
  });

  it("rejects text that is not JSON, and an oversized file", () => {
    expect(parseMap(enc("{nope"))).toBeInstanceOf(Error);
    expect(parseMap(new Uint8Array(65 * 1024 * 1024))).toBeInstanceOf(Error);
  });
});

describe("matchMap", () => {
  const map = parsed(doc());
  const summary = (over: { checkpoint?: string; revision?: string | null }) => {
    const s = fakeSummary();
    s.manifest.model.checkpoint = over.checkpoint ?? "tiny-random-gemma3";
    s.manifest.model.revision = over.revision ?? null;
    s.manifest.model.num_layers = 3;
    s.model.components = [0, 1, 2].map((layer) => ({
      kind: "mlp.intermediate",
      layer,
      width: 48,
      module_path: "m",
      hook: "forward_pre" as const,
      semantics: "s",
    }));
    return s;
  };

  it("accepts the same id, revision and widths", () => {
    expect(matchMap(map, summary({}), "mlp.intermediate")).toEqual({
      ok: true,
    });
  });
  it("rejects a different model id", () => {
    const r = matchMap(
      map,
      summary({ checkpoint: "other" }),
      "mlp.intermediate",
    );
    expect(r.ok).toBe(false);
  });
  it("rejects a different revision", () => {
    const r = matchMap(map, summary({ revision: "abc" }), "mlp.intermediate");
    expect(r.ok).toBe(false);
  });
  it("rejects different widths, including a missing layer", () => {
    const s = summary({});
    s.model.components[1]!.width = 64;
    expect(matchMap(map, s, "mlp.intermediate").ok).toBe(false);
    const t = summary({});
    t.model.components.pop();
    expect(matchMap(map, t, "mlp.intermediate").ok).toBe(false);
  });
  it("has the exact fallback status text", () => {
    expect(MAP_MISMATCH_STATUS).toBe(
      "This map was made for a different model; showing blocks.",
    );
  });
});
