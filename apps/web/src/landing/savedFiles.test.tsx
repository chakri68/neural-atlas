import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { GalleryEntry } from "./Gallery";

const fc = vi.hoisted(() => ({
  sizes: new Map<string, number>(),
  pruned: [] as Set<string>[],
  cleared: 0,
}));
vi.mock("../app/fileCache", () => ({
  savedSizes: vi.fn(async () => new Map(fc.sizes)),
  pruneSaved: vi.fn(async (s: Set<string>) => {
    fc.pruned.push(s);
    for (const k of [...fc.sizes.keys()]) if (!s.has(k)) fc.sizes.delete(k);
  }),
  clearSaved: vi.fn(async () => {
    fc.cleared++;
    fc.sizes.clear();
  }),
}));

import { Gallery } from "./Gallery";
import { SavedFiles, useSavedFiles } from "./SavedFiles";

const entry = (id: string, sha256?: string): GalleryEntry => ({
  id,
  title: id,
  file: `${id}.natlas`,
  model: "m",
  checkpoint: "m",
  revision: null,
  prompt_excerpt: "p",
  tokens: 4,
  size_bytes: 1000,
  provenance: "recorded",
  license_note: "n",
  ...(sha256 ? { sha256 } : {}),
});
const A = "a".repeat(64);
const B = "b".repeat(64);
const GONE = "c".repeat(64);
const entries = [entry("one", A), entry("two", B), entry("three")];

function Harness() {
  const saved = useSavedFiles(entries);
  return (
    <>
      <Gallery entries={entries} saved={saved.sizes} onOpen={() => {}} />
      <SavedFiles saved={saved} />
    </>
  );
}

beforeEach(() => {
  fc.sizes = new Map([
    [A, 2 * 1024 * 1024],
    [GONE, 5000],
  ]);
  fc.pruned = [];
  fc.cleared = 0;
});
afterEach(cleanup);

describe("saved example files", () => {
  it("labels the saved card and prunes entries no longer listed", async () => {
    render(<Harness />);
    await waitFor(() =>
      expect(
        screen.getAllByText("Saved on this device · 2.0 MiB"),
      ).toHaveLength(1),
    );
    expect(fc.pruned[0]).toEqual(new Set([A, B]));
    expect(screen.getByRole("button", { name: /one/ }).textContent).toContain(
      "Saved on this device",
    );
    expect(
      screen.getByRole("button", { name: /two/ }).textContent,
    ).not.toContain("Saved on this device");
  });

  it("clears with one control showing the total, then hides it", async () => {
    render(<Harness />);
    const clear = await screen.findByRole("button", {
      name: "Clear saved recordings (2.0 MiB)",
    });
    clear.click();
    await waitFor(() =>
      expect(screen.queryByText(/Saved on this device/)).toBeNull(),
    );
    expect(fc.cleared).toBe(1);
    expect(screen.queryByRole("button", { name: /Clear saved/ })).toBeNull();
  });
});
