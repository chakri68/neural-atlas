// @vitest-environment node
import {
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  statSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { buildGallery } from "./build-gallery.mjs";

const FIXTURE = new URL(
  "../../../examples/fixtures/tiny-valid.natlas",
  import.meta.url,
);

describe("build-gallery", () => {
  it("lists a capture directory with the tiny fixture", async () => {
    const dir = mkdtempSync(join(tmpdir(), "gallery-"));
    const file = join(dir, "tiny-synthetic.natlas");
    copyFileSync(FIXTURE, file);
    const entries = await buildGallery({ captures: dir, synthetic: null });
    expect(entries).toHaveLength(1);
    expect(entries[0]).toMatchObject({
      id: "tiny-synthetic",
      file: "tiny-synthetic.natlas",
      provenance: "synthetic",
      tokens: 14,
      size_bytes: statSync(file).size,
    });
    expect(entries[0].prompt_excerpt.length).toBeGreaterThan(0);
  });

  it("puts the bundled synthetic fixture first, then suite order", async () => {
    const dir = mkdtempSync(join(tmpdir(), "gallery-"));
    mkdirSync(dir, { recursive: true });
    for (const n of ["haiku", "capital", "zzz"])
      copyFileSync(FIXTURE, join(dir, `${n}.natlas`));
    const entries = await buildGallery({
      captures: dir,
      synthetic: new URL(
        "../public/examples/tiny-synthetic.natlas",
        import.meta.url,
      ).pathname,
    });
    expect(entries.map((e) => e.id)).toEqual([
      "tiny-synthetic",
      "capital",
      "haiku",
      "zzz",
    ]);
  });

  it("tolerates a missing captures directory", async () => {
    const entries = await buildGallery({
      captures: join(tmpdir(), "no-such-dir-xyz"),
      synthetic: null,
    });
    expect(entries).toEqual([]);
  });

  it("keeps the bundled copy byte-equal to the fixture", () => {
    const a = readFileSync(FIXTURE);
    const b = readFileSync(
      new URL("../public/examples/tiny-synthetic.natlas", import.meta.url),
    );
    expect(Buffer.compare(a, b)).toBe(0);
  });
});
