import { existsSync, mkdtempSync, readdirSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { build } from "vite";
import { describe, expect, it } from "vitest";
import { CSP } from "../csp";

/**
 * Runtime code generation, minified or not. Minifiers drop the `new` from `new Function(...)`,
 * so a bare `Function(` call (not `isFunction(` or `x.Function(`) must also count.
 */
const CODEGEN = /(?:^|[^\w.$])Function\(|\beval\(/m;

describe("production build", () => {
  it("has the exact CSP meta and no inlined fonts", async () => {
    const outDir = mkdtempSync(join(tmpdir(), "natlas-build-"));
    await build({
      root: resolve(process.cwd()),
      logLevel: "silent",
      build: { outDir, emptyOutDir: true },
    });
    const html = readFileSync(join(outDir, "index.html"), "utf8").replaceAll(
      "&#39;",
      "'",
    );
    expect(html).toContain(`content="${CSP}"`);
    expect(html).toContain('http-equiv="Content-Security-Policy"');
    const assets = join(outDir, "assets");
    // Only our worker chunk is held to the no-codegen rule here. The main bundle is excluded on
    // purpose: Pixi v8 keeps its `new Function` code paths in the bundle even though
    // `pixi.js/unsafe-eval` replaces them at runtime, so a text check there cannot pass. That the
    // page really runs under the CSP (no 'unsafe-eval') is checked by the e2e suite (Task 9).
    const workerFiles = readdirSync(assets).filter((f) =>
      /^worker.*\.js$/.test(f),
    );
    expect(workerFiles.length).toBeGreaterThan(0);
    for (const f of workerFiles) {
      expect(readFileSync(join(assets, f), "utf8")).not.toMatch(CODEGEN);
    }
    const css = readdirSync(assets).filter((f) => f.endsWith(".css"));
    expect(css.length).toBeGreaterThan(0);
    for (const f of css) {
      expect(readFileSync(join(assets, f), "utf8")).not.toContain("data:font");
    }
  }, 60_000);

  it("lists only gallery entries whose files are shipped", async () => {
    const outDir = mkdtempSync(join(tmpdir(), "natlas-gallery-"));
    await build({
      root: resolve(process.cwd()),
      logLevel: "silent",
      build: { outDir, emptyOutDir: true },
    });
    const dir = join(outDir, "examples");
    const entries = JSON.parse(
      readFileSync(join(dir, "index.json"), "utf8"),
    ) as { file: string; provenance: string }[];
    expect(entries.length).toBeGreaterThan(0);
    for (const e of entries) expect(existsSync(join(dir, e.file))).toBe(true);
    // The default build ships only the bundled synthetic fixture.
    expect(entries.map((e) => e.provenance)).toEqual(
      entries.map(() => "synthetic"),
    );
  }, 60_000);

  it("ships no runtime code generation (CSP has no unsafe-eval)", async () => {
    // Our own archive code: the reader and the worker entry, bundled with their dependencies.
    const outDir = mkdtempSync(join(tmpdir(), "natlas-lib-"));
    await build({
      root: resolve(process.cwd()),
      logLevel: "silent",
      configFile: false,
      build: {
        outDir,
        emptyOutDir: true,
        minify: false,
        lib: {
          entry: {
            archive: resolve(process.cwd(), "src/trace/archive.ts"),
            worker: resolve(process.cwd(), "src/trace/worker.ts"),
          },
          formats: ["es"],
        },
      },
    });
    const files = readdirSync(outDir)
      .filter((f) => f.endsWith(".js"))
      .map((f) => join(outDir, f));
    expect(files.length).toBeGreaterThan(0);
    for (const f of files) {
      expect(readFileSync(f, "utf8")).not.toMatch(CODEGEN);
    }
    const all = files.map((f) => readFileSync(f, "utf8")).join("\n");
    expect(all).toContain("validate");
    expect(all).toContain("getUnitTile");
  }, 60_000);
});
