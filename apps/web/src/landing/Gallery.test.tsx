import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  Gallery,
  parseIndex,
  resolveEntryUrl,
  type GalleryEntry,
} from "./Gallery";

afterEach(cleanup);

const base = {
  model: "google/gemma-3-1b-it",
  checkpoint: "google/gemma-3-1b-it",
  revision: "abc",
  prompt_excerpt: "What is the capital of India?",
  tokens: 40,
  size_bytes: 3_500_000,
};
const entries: GalleryEntry[] = [
  {
    ...base,
    id: "tiny-synthetic",
    title: "Tiny synthetic",
    file: "tiny-synthetic.natlas",
    provenance: "synthetic",
    license_note: "Synthetic test data; not model output.",
  },
  {
    ...base,
    id: "capital",
    title: "Capital",
    file: "capital.natlas",
    provenance: "recorded",
    license_note: "Gemma 3 1B output, subject to the Gemma Terms of Use.",
  },
];

describe("Gallery", () => {
  it("shows SYNTHETIC only on the synthetic card, and licence notes on both", () => {
    render(<Gallery entries={entries} onOpen={() => {}} />);
    expect(screen.getAllByText("SYNTHETIC")).toHaveLength(1);
    expect(
      screen.getByText("Gemma 3 1B output, subject to the Gemma Terms of Use."),
    ).toBeTruthy();
    expect(
      screen.getByText("Synthetic test data; not model output."),
    ).toBeTruthy();
    expect(screen.getAllByText("MLP neurons")).toHaveLength(2);
    expect(screen.getAllByText("40 tokens")).toBeTruthy();
    expect(screen.getAllByText("3.3 MiB")).toBeTruthy();
  });

  it("opens the card with its resolved URL", () => {
    const onOpen = vi.fn();
    render(<Gallery entries={entries} onOpen={onOpen} />);
    screen.getByRole("button", { name: /Capital/ }).click();
    expect(onOpen).toHaveBeenCalledWith(
      expect.objectContaining({
        name: "capital.natlas",
        url: expect.stringMatching(/examples\/capital\.natlas$/),
      }),
    );
  });
});

describe("resolveEntryUrl", () => {
  it("accepts plain file names and refuses anything else", () => {
    expect(resolveEntryUrl("./examples/", "a.natlas")).toMatch(/a\.natlas$/);
    expect(
      resolveEntryUrl("./examples/", "https://evil.example/a.natlas"),
    ).toBeNull();
    expect(
      resolveEntryUrl("./examples/", "//evil.example/a.natlas"),
    ).toBeNull();
    expect(resolveEntryUrl("./examples/", "../a.natlas")).toBeNull();
    expect(resolveEntryUrl("./examples/", "a.txt")).toBeNull();
  });
  it("refuses a cross-origin base", () => {
    expect(resolveEntryUrl("https://cdn.example/x/", "a.natlas")).toBeNull();
  });
});

describe("examples index", () => {
  const raw = (extra: object) => ({
    ...base,
    id: "capital",
    title: "Capital",
    file: "capital.natlas",
    provenance: "recorded",
    license_note: "n",
    ...extra,
  });

  it("accepts the optional map and sha256 fields", () => {
    const out = parseIndex([
      raw({
        sha256: "a".repeat(64),
        map: "gemma-3-1b-it.map.json",
        map_sha256: "b".repeat(64),
      }),
    ]);
    expect(out).toHaveLength(1);
    expect(out[0]).toMatchObject({
      map: "gemma-3-1b-it.map.json",
      map_sha256: "b".repeat(64),
    });
  });

  it("still accepts an entry with no map", () => {
    expect(parseIndex([raw({})])).toHaveLength(1);
  });

  it("drops an unsafe map name or a malformed sha256 instead of trusting it", () => {
    expect(
      parseIndex([raw({ map: "../evil.map.json" })])[0]!.map,
    ).toBeUndefined();
    expect(
      parseIndex([raw({ map: "https://x/y.map.json" })])[0]!.map,
    ).toBeUndefined();
    expect(parseIndex([raw({ sha256: "zz" })])[0]!.sha256).toBeUndefined();
  });

  it("passes the sha256 and the map to onOpen", () => {
    const onOpen = vi.fn();
    const e: GalleryEntry = {
      ...entries[1]!,
      sha256: "a".repeat(64),
      map: "m.map.json",
      map_sha256: "b".repeat(64),
    };
    render(<Gallery entries={[e]} onOpen={onOpen} />);
    screen.getByRole("button", { name: /Capital/ }).click();
    expect(onOpen).toHaveBeenCalledWith(
      expect.objectContaining({
        sha256: "a".repeat(64),
        map: {
          url: expect.stringMatching(/examples\/m\.map\.json$/),
          sha256: "b".repeat(64),
        },
      }),
    );
  });

  it("resolves map names only when they are plain .map.json files", () => {
    expect(resolveEntryUrl("./examples/", "g.map.json")).toBeNull();
  });
});
