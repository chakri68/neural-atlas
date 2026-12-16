// @vitest-environment node
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { NatlasArchive } from "./archive";
import { NatlasError } from "./errors";
import { decodeFloat16 } from "./float16";
import {
  blobOf,
  editJson,
  editSafetensorsHeader,
  fixture,
  readZip,
  rewriteZip,
  writeZip,
} from "./testing/zip";

const expected = JSON.parse(
  readFileSync(
    new URL("../../../../examples/fixtures/expected.json", import.meta.url),
    "utf8",
  ),
);
const CHUNK0 = "tensors/mlp/layer_000/chunk_000.safetensors";
const open = (b: Uint8Array) => NatlasArchive.open(blobOf(b));

async function failure(b: Uint8Array | Blob): Promise<NatlasError> {
  try {
    await NatlasArchive.open(b instanceof Blob ? b : blobOf(b));
  } catch (e) {
    expect(e).toBeInstanceOf(NatlasError);
    return e as NatlasError;
  }
  throw new Error("expected open to reject");
}

const detail = (e: NatlasError) => e.details.join("\n");

describe("valid fixture", () => {
  it("opens and decodes exact values", async () => {
    const a = await open(fixture("tiny-valid.natlas"));
    expect(a.tokens).toEqual(expected.tokens);
    const layer = await a.readLayer("mlp.intermediate", 0);
    expect(layer.positions).toBe(13);
    expect(layer.width).toBe(48);
    for (let p = 0; p < 3; p++) {
      for (let u = 0; u < 8; u++) {
        expect(layer.data[p * 48 + u]).toBe(expected.layer0_values[p][u]);
      }
    }
    expect(
      a.stats.kinds["mlp.intermediate"]!.layers[0]!.percentiles_content,
    ).toEqual(expected.stats_headline.layer0_percentiles_content);
  });

  it("verifies everything with progress", async () => {
    const a = await open(fixture("tiny-valid.natlas"));
    const seen: number[] = [];
    await a.verifyAll((d) => seen.push(d));
    expect(seen.at(-1)).toBe(Object.keys(a.checksums.entries).length);
  });
});

describe("corrupt fixtures", () => {
  it("bad checksum opens but fails on read and verifyAll", async () => {
    const a = await open(fixture("tiny-bad-checksum.natlas"));
    const bad = await Promise.allSettled(
      [0, 1, 2].map((l) => a.readLayer("mlp.intermediate", l)),
    );
    const rejected = bad.filter((r) => r.status === "rejected");
    expect(rejected.length).toBeGreaterThan(0);
    const err = (rejected[0] as PromiseRejectedResult).reason as NatlasError;
    expect(err.code).toBe("damaged");
    expect(err.entry).toMatch(/^tensors\//);
    expect(err.userMessage).toBe(
      `This recording is damaged: ${err.entry} doesn't match its checksum.`,
    );
    await expect(a.verifyAll()).rejects.toMatchObject({ code: "damaged" });
  });

  it("bad path is invalid", async () => {
    const e = await failure(fixture("tiny-bad-path.natlas"));
    expect(e.code).toBe("invalid");
    expect(detail(e)).toContain("path");
    expect(e.userMessage).toBe(
      "This file isn't a valid Neural Atlas recording.",
    );
  });

  it("bad version is a version error", async () => {
    const e = await failure(fixture("tiny-bad-version.natlas"));
    expect(e.code).toBe("version");
    expect(e.userMessage).toContain("format 2");
    expect(e.userMessage).toBe(
      "This recording was made by a newer version of Neural Atlas (format 2). Update the viewer to open it.",
    );
  });

  it("bad shape fails on open", async () => {
    const e = await failure(fixture("tiny-bad-shape.natlas"));
    expect(e.code).toBe("invalid");
    expect(detail(e)).toContain("shape");
  });
});

describe("float16", () => {
  it("decodes special values exactly", () => {
    const bytes = new Uint8Array(
      new Uint16Array([0, 0x8000, 1, 0x3c00, 0x7bff, 0x7c00, 0xfc00, 0x7e00])
        .buffer,
    );
    const out = decodeFloat16(bytes);
    expect(out[0]).toBe(0);
    expect(Object.is(out[1], -0)).toBe(true);
    expect(out[2]).toBeCloseTo(5.960464477539063e-8, 20);
    expect(out[3]).toBe(1);
    expect(out[4]).toBe(65504);
    expect(out[5]).toBe(Infinity);
    expect(out[6]).toBe(-Infinity);
    expect(out[7]).toBeNaN();
  });
});

describe("hostile input", () => {
  const valid = fixture("tiny-valid.natlas");

  it("rejects random bytes, empty and truncated files as invalid", async () => {
    const random = new Uint8Array(5000);
    for (let i = 0; i < random.length; i++) random[i] = (i * 2654435761) >>> 24;
    const cases = [random, new Uint8Array(0)];
    for (const cut of [
      10,
      100,
      Math.floor(valid.length / 2),
      valid.length - 10,
    ]) {
      cases.push(valid.slice(0, cut));
    }
    for (const c of cases) expect((await failure(c)).code).toBe("invalid");
  });

  it("rejects a ~1 MiB tokens.json of empty objects quickly", async () => {
    const big = new TextEncoder().encode("[" + "{},".repeat(350_000) + "{}]");
    const zip = rewriteZip(valid, { replace: { "tokens.json": big } });
    const t0 = performance.now();
    const e = await failure(zip);
    expect(e.code).toBe("invalid");
    expect(performance.now() - t0).toBeLessThan(2000);
  });

  it("rejects duplicate, encrypted, compressed, absolute and backslash entries", async () => {
    const files = readZip(valid);
    const cases: [string, Uint8Array][] = [
      [
        "duplicate",
        writeZip([...files, { name: "stats.json", data: new Uint8Array(2) }]),
      ],
      [
        "encrypted",
        writeZip(
          files.map((f) => (f.name === "stats.json" ? { ...f, flags: 1 } : f)),
        ),
      ],
      [
        "compression",
        writeZip(
          files.map((f) => (f.name === "stats.json" ? { ...f, method: 8 } : f)),
        ),
      ],
      [
        "unsafe path",
        writeZip([...files, { name: "/abs.txt", data: new Uint8Array(1) }]),
      ],
      [
        "unsafe path",
        writeZip([...files, { name: "a\\b", data: new Uint8Array(1) }]),
      ],
      [
        "unsafe path",
        writeZip([...files, { name: "x/../y", data: new Uint8Array(1) }]),
      ],
    ];
    for (const [word, zip] of cases) {
      const e = await failure(zip);
      expect(e.code).toBe("invalid");
      expect(detail(e)).toContain(word);
    }
  });

  it("rejects a forged ZIP64 extra field with a readable detail", async () => {
    const files = readZip(valid);
    // id 0x0001 claims 0xffff bytes but only 2 follow.
    const extra = new Uint8Array([1, 0, 0xff, 0xff, 9, 9]);
    const zip = writeZip(
      files.map((f) =>
        f.name === "stats.json"
          ? { ...f, forgeCentral: { size: 0xffffffff, extra } }
          : f,
      ),
    );
    const e = await failure(zip);
    expect(e.code).toBe("invalid");
    expect(detail(e)).toContain("ZIP64");
    expect(detail(e)).not.toMatch(/RangeError|offset|bounds/i);
  });

  it("rejects an oversized JSON entry", async () => {
    const files = readZip(valid);
    const zip = writeZip([
      ...files,
      { name: "big.json", data: new Uint8Array(64 * 1024 * 1024 + 1) },
    ]);
    const e = await failure(zip);
    expect(detail(e)).toContain("JSON entry");
  });

  it("rejects missing required entries", async () => {
    const e = await failure(rewriteZip(valid, { drop: ["events.json"] }));
    expect(detail(e)).toContain("missing required entries");
  });

  it("rejects malformed JSON", async () => {
    const e = await failure(
      rewriteZip(valid, {
        replace: { "stats.json": new TextEncoder().encode("{nope") },
      }),
    );
    expect(detail(e)).toContain("not valid JSON");
  });
});

describe("cross-entry checks", () => {
  const valid = fixture("tiny-valid.natlas");
  const edit = (name: string, fn: (o: any) => unknown) =>
    rewriteZip(valid, {
      replace: {
        [name]: editJson(readZip(valid).find((e) => e.name === name)!.data, fn),
      },
    });

  it("rejects unknown extra entries", async () => {
    const e = await failure(
      rewriteZip(valid, {
        add: [{ name: "extra.bin", data: new Uint8Array(3) }],
      }),
    );
    expect(detail(e)).toContain("unexpected entry");
  });

  it("treats prototype-named entries as unexpected, not damaged", async () => {
    for (const name of ["constructor", "toString", "__proto__"]) {
      const e = await failure(
        rewriteZip(valid, {
          add: [{ name, data: new Uint8Array(3) }],
          recompute: false,
        }),
      );
      expect(e.code).toBe("invalid");
      expect(detail(e)).toContain("no checksum listed");
    }
    const e = await failure(
      rewriteZip(valid, {
        add: [{ name: "constructor", data: new Uint8Array(3) }],
      }),
    );
    expect(e.code).toBe("invalid");
    expect(detail(e)).toContain("unexpected entry");
  });

  it("rejects a missing checksum", async () => {
    const e = await failure(
      rewriteZip(valid, {
        add: [{ name: "extra.bin", data: new Uint8Array(3) }],
        replace: {
          "checksums.json": editJson(
            readZip(valid).find((x) => x.name === "checksums.json")!.data,
            () => undefined,
          ),
        },
        recompute: false,
      }),
    );
    expect(detail(e)).toContain("no checksum listed");
  });

  it("rejects a chunk width that disagrees with model.json", async () => {
    const e = await failure(
      edit("model.json", (m) => void (m.components[0].width = 49)),
    );
    expect(detail(e)).toContain("width");
  });

  it("rejects an entry referenced twice", async () => {
    const e = await failure(
      edit(
        "tensors/index.json",
        (i) => void (i.chunks[1].entry = i.chunks[0].entry),
      ),
    );
    expect(detail(e)).toContain("more than once");
  });

  it("rejects a stats token_rms of the wrong length", async () => {
    const e = await failure(
      edit(
        "stats.json",
        (s) => void s.kinds["mlp.intermediate"].layers[0].token_rms.pop(),
      ),
    );
    expect(detail(e)).toContain("token_rms");
  });

  it("rejects out-of-range max position and unit", async () => {
    const e = await failure(
      edit("stats.json", (s) => {
        const l = s.kinds["mlp.intermediate"].layers[0];
        l.max.position = 500;
        l.max.unit = 500;
      }),
    );
    expect(detail(e)).toContain("max.position");
    expect(detail(e)).toContain("max.unit");
  });

  it("rejects event positions outside the tokens", async () => {
    const e = await failure(
      edit("events.json", (ev) => void (ev[0].predicted_position = 9999)),
    );
    expect(detail(e)).toContain("predicted_position");
  });

  it("rejects token position and unrecorded rules", async () => {
    const a = await failure(
      edit("tokens.json", (t) => void (t[2].position = 7)),
    );
    expect(detail(a)).toContain("positions");
    const b = await failure(
      edit("tokens.json", (t) => void (t[0].recorded = false)),
    );
    expect(detail(b)).toContain("unrecorded");
  });

  it("rejects a num_layers that disagrees with the components or is huge", async () => {
    for (const n of [100_000_000, 1, 4097]) {
      const e = await failure(
        edit("manifest.json", (m) => void (m.model.num_layers = n)),
      );
      expect(e.code).toBe("invalid");
      expect(detail(e)).toContain("num_layers");
    }
  });

  it("rejects a recording of more than 65,536 tokens with a specific detail", async () => {
    const e = await failure(
      edit("tokens.json", (t) => {
        const last = t[t.length - 1];
        for (let i = t.length; i < 65_537; i++)
          t.push({ ...last, position: i });
      }),
    );
    expect(e.userMessage).toBe(
      "This file isn't a valid Neural Atlas recording.",
    );
    expect(e.details[0]).toBe(
      "This recording is too long for this viewer (more than 65,536 tokens).",
    );
  });

  it("rejects a coverage gap", async () => {
    const e = await failure(
      edit("tensors/index.json", (i) => {
        i.chunks[0].position_start = 1;
        i.chunks[0].shape[0] = 12;
      }),
    );
    expect(detail(e)).toContain("coverage");
  });

  it("rejects an oversized safetensors header", async () => {
    const chunk = readZip(valid)
      .find((e) => e.name === CHUNK0)!
      .data.slice();
    new DataView(chunk.buffer).setBigUint64(0, 1n << 40n, true);
    const e = await failure(
      rewriteZip(valid, { replace: { [CHUNK0]: chunk } }),
    );
    expect(detail(e)).toContain("header length");
  });

  it("rejects out-of-bounds data offsets", async () => {
    const chunk = editSafetensorsHeader(
      readZip(valid).find((e) => e.name === CHUNK0)!.data,
      (h) => {
        h.values.data_offsets = [0, 99999];
      },
    );
    const e = await failure(
      rewriteZip(valid, { replace: { [CHUNK0]: chunk } }),
    );
    expect(detail(e)).toContain("out of bounds");
  });

  it("flags a damaged JSON entry as damaged on open", async () => {
    const files = readZip(valid).map((f) =>
      f.name === "model.json"
        ? {
            ...f,
            data: new TextEncoder().encode(
              " " + new TextDecoder().decode(f.data),
            ),
          }
        : f,
    );
    const err = await failure(writeZip(files));
    expect(err.code).toBe("damaged");
    expect(err.entry).toBe("model.json");
  });
});
