import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { Ajv2020 } from "ajv/dist/2020.js";
import { describe, expect, it } from "vitest";
import type { NatlasManifest, NatlasMap, NatlasTokens } from "../src/index";
import { validateNatlasMap } from "../src/validators.js";

const pkg = (p: string) => fileURLToPath(new URL(`../${p}`, import.meta.url));
const json = (p: string) => JSON.parse(readFileSync(pkg(p), "utf8")) as unknown;

describe("generated types", () => {
  it("match the committed src/types.ts (no drift)", () => {
    const tmp = join(mkdtempSync(join(tmpdir(), "natlas-types-")), "types.ts");
    execFileSync("node", [pkg("scripts/gen-types.mjs"), tmp]);
    expect(readFileSync(tmp, "utf8")).toBe(
      readFileSync(pkg("src/types.ts"), "utf8"),
    );
  });

  it("precompiled validators match the committed src/validators.js (no drift)", () => {
    const tmp = join(
      mkdtempSync(join(tmpdir(), "natlas-val-")),
      "validators.js",
    );
    execFileSync("node", [pkg("scripts/gen-validators.mjs"), tmp]);
    expect(readFileSync(tmp, "utf8")).toBe(
      readFileSync(pkg("src/validators.js"), "utf8"),
    );
  });

  it("exports every named type", () => {
    const src = readFileSync(pkg("src/types.ts"), "utf8");
    for (const n of [
      "NatlasManifest",
      "NatlasModel",
      "NatlasTokens",
      "TokenRecord",
      "NatlasEvents",
      "NatlasTensorIndex",
      "NatlasStats",
      "NatlasChecksums",
      "NatlasMap",
      "NatlasMapPart",
    ]) {
      expect(src).toMatch(new RegExp(`export (interface|type) ${n}\\b`));
    }
  });

  it("accept the valid fixture's manifest and tokens", () => {
    const manifest = json(
      "test/fixtures/tiny-valid.manifest.json",
    ) as NatlasManifest;
    const tokens = json("test/fixtures/tiny-valid.tokens.json") as NatlasTokens;
    const first = tokens[0] satisfies NatlasTokens[number] | undefined;
    expect(first?.position).toBe(0);

    const ajv = new Ajv2020({ strict: false });
    const vm = ajv.compile(json("schema/manifest.schema.json") as object);
    const vt = ajv.compile(json("schema/tokens.schema.json") as object);
    expect(vm(manifest)).toBe(true);
    expect(vt(tokens)).toBe(true);
  });
});

describe("natlas-map schema", () => {
  const map = json("test/fixtures/tiny.map.json") as NatlasMap;

  it("accepts the tiny map fixture through the precompiled validator", () => {
    expect(validateNatlasMap(map)).toBe(true);
    expect(map.parts.length).toBe(map.settings.k + 1);
  });

  it("rejects a wrong format, an extra field and a bad base64 string", () => {
    expect(validateNatlasMap({ ...map, format: "natlas" })).toBe(false);
    expect(validateNatlasMap({ ...map, extra: 1 })).toBe(false);
    expect(
      validateNatlasMap({
        ...map,
        neurons: { ...map.neurons, part: "AA*A" },
      }),
    ).toBe(false);
    expect(validateNatlasMap({ ...map, parts: [] })).toBe(false);
  });
});
