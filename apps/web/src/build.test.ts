import { mkdtempSync, readdirSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { build } from "vite";
import { describe, expect, it } from "vitest";
import { CSP } from "../csp";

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
    for (const f of readdirSync(assets).filter((f) => f.endsWith(".js"))) {
      const js = readFileSync(join(assets, f), "utf8");
      expect(js).not.toMatch(/new Function\(/);
      expect(js).not.toMatch(/\beval\(/);
    }
    const css = readdirSync(assets).filter((f) => f.endsWith(".css"));
    expect(css.length).toBeGreaterThan(0);
    for (const f of css) {
      expect(readFileSync(join(assets, f), "utf8")).not.toContain("data:font");
    }
  }, 60_000);

  it("ships no runtime code generation (CSP has no unsafe-eval)", async () => {
    // main.tsx may not import the archive reader yet, so also bundle the reader itself.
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
          entry: resolve(process.cwd(), "src/trace/archive.ts"),
          formats: ["es"],
        },
      },
    });
    const files = readdirSync(outDir)
      .filter((f) => f.endsWith(".js"))
      .map((f) => join(outDir, f));
    expect(files.length).toBeGreaterThan(0);
    for (const f of files) {
      const js = readFileSync(f, "utf8");
      expect(js).not.toMatch(/new Function\(/);
      expect(js).not.toMatch(/\beval\(/);
      expect(js).toContain("validate");
    }
  }, 60_000);
});
