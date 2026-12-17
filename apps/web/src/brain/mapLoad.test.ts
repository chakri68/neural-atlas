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
import { candidateMaps, fetchLabMap, mapSerial } from "./mapLoad";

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
) => ({
  file,
  model_id,
  revision: null,
  parts: 25,
  reviewed,
});

beforeEach(() => vi.clearAllMocks());

describe("candidateMaps", () => {
  it("reads the re-map number from the file name", () => {
    expect(mapSerial("g.map.json")).toBe(0);
    expect(mapSerial("g-2.map.json")).toBe(2);
    expect(mapSerial("g-10.map.json")).toBe(10);
  });

  it("keeps only maps for this model and revision, reviewed first, then newest", () => {
    const out = candidateMaps(
      [
        entry("t.map.json"),
        entry("t-2.map.json"),
        entry("t-10.map.json"),
        entry("t-1.map.json", true),
        entry("o.map.json", true, "other"),
        { ...entry("r.map.json", true), revision: "abc" },
      ],
      summary(),
    ).map((m) => m.file);
    expect(out).toEqual([
      "t-1.map.json",
      "t-10.map.json",
      "t-2.map.json",
      "t.map.json",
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
