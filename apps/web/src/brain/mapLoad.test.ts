// @vitest-environment node
import { readFileSync } from "node:fs";
import { beforeEach, describe, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({
  listMaps: vi.fn(),
  fetchMapBytes: vi.fn(),
}));
vi.mock("../lab/api", () => api);
vi.mock("../app/session", () => ({ download: vi.fn() }));

import { fakeSummary } from "../workspace/testing";
import { candidateMaps, fetchLabMap } from "./mapLoad";

const text = readFileSync(
  new URL(
    "../../../../packages/trace-schema/test/fixtures/tiny.map.json",
    import.meta.url,
  ),
);
const summary = () => {
  const s = fakeSummary();
  s.manifest.model.checkpoint = "tiny-random-gemma3";
  return s;
};
const entry = (
  file: string,
  reviewed = false,
  model_id = "tiny-random-gemma3",
  mtime_ns = 0,
) => ({
  file,
  model_id,
  revision: null,
  parts: 25,
  reviewed,
  mtime_ns,
});

beforeEach(() => vi.clearAllMocks());

describe("candidateMaps", () => {
  it("keeps only maps for this model and revision, reviewed first, then newest by mtime", () => {
    const out = candidateMaps(
      [
        entry("t.map.json", false, undefined, 5),
        entry("t-2.map.json", false, undefined, 9),
        // A model slug ending in digits must not confuse the order.
        entry("t-3.map.json", false, undefined, 1),
        entry("t-1.map.json", true, undefined, 2),
        entry("a.map.json", false, undefined, 5),
        entry("o.map.json", true, "other"),
        { ...entry("r.map.json", true), revision: "abc" },
      ],
      summary(),
    ).map((m) => m.file);
    expect(out).toEqual([
      "t-1.map.json",
      "t-2.map.json",
      "a.map.json",
      "t.map.json",
      "t-3.map.json",
    ]);
  });
});

describe("fetchLabMap", () => {
  it("fetches and parses the best match", async () => {
    api.listMaps.mockResolvedValue([
      entry("t.map.json"),
      entry("t-1.map.json"),
    ]);
    api.fetchMapBytes.mockResolvedValue(new Uint8Array(text));
    const r = await fetchLabMap(summary(), new AbortController().signal);
    expect(api.fetchMapBytes.mock.calls[0]![0]).toBe("t-1.map.json");
    expect(r).not.toBeInstanceOf(Error);
    expect(r).not.toBeNull();
  });

  it("falls through to a lower-ranked map when the best one does not match", async () => {
    const wrong = JSON.parse(text.toString("utf8"));
    wrong.model.widths = [48, 48, 49];
    api.listMaps.mockResolvedValue([
      entry("t-2.map.json", false, undefined, 9),
      entry("t.map.json", false, undefined, 1),
    ]);
    api.fetchMapBytes.mockImplementation(async (f: string) =>
      f === "t-2.map.json"
        ? new TextEncoder().encode(JSON.stringify(wrong))
        : new Uint8Array(text),
    );
    const s = summary();
    s.manifest.model.num_layers = 3;
    s.coverage.kinds = ["mlp.intermediate"];
    s.model.components = [0, 1, 2].map((layer) => ({
      kind: "mlp.intermediate",
      layer,
      width: 48,
      module_path: "m",
      hook: "forward_pre" as const,
      semantics: "s",
    }));
    const r = await fetchLabMap(s, new AbortController().signal);
    expect(api.fetchMapBytes.mock.calls.map((c) => c[0])).toEqual([
      "t-2.map.json",
      "t.map.json",
    ]);
    expect(r).not.toBeInstanceOf(Error);
    expect((r as { model: { widths: number[] } }).model.widths).toEqual([
      48, 48, 48,
    ]);
  });

  it("returns null when the lab has no map for this model", async () => {
    api.listMaps.mockResolvedValue([entry("o.map.json", true, "other")]);
    expect(
      await fetchLabMap(summary(), new AbortController().signal),
    ).toBeNull();
    expect(api.fetchMapBytes).not.toHaveBeenCalled();
  });

  it("returns an Error for a damaged map", async () => {
    api.listMaps.mockResolvedValue([entry("t.map.json")]);
    api.fetchMapBytes.mockResolvedValue(new TextEncoder().encode("{}"));
    expect(
      await fetchLabMap(summary(), new AbortController().signal),
    ).toBeInstanceOf(Error);
  });
});
