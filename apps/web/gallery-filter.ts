import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import type { Plugin } from "vite";

/**
 * Production build only: drops gallery entries whose file is not shipped under the built
 * `examples/` folder. The default build ships only the synthetic fixture, so it lists only that
 * card; real recordings are listed only when shipped or when VITE_EXAMPLES_BASE points at their host (see the README).
 */
export function galleryFilterPlugin(): Plugin {
  let outDir = "";
  let hosted = false;
  return {
    name: "natlas-gallery-filter",
    apply: "build",
    configResolved(config) {
      outDir = resolve(config.root, config.build.outDir);
      hosted = Boolean(config.env.VITE_EXAMPLES_BASE);
    },
    closeBundle() {
      const dir = join(outDir, "examples");
      const index = join(dir, "index.json");
      if (!existsSync(index)) return;
      const entries = JSON.parse(readFileSync(index, "utf8")) as {
        file?: unknown;
        provenance?: unknown;
        map?: unknown;
        map_sha256?: unknown;
      }[];
      // With VITE_EXAMPLES_BASE set, recorded entries are hosted elsewhere and stay listed.
      const kept = entries.filter(
        (e) =>
          typeof e.file === "string" &&
          ((hosted && e.provenance === "recorded") ||
            existsSync(join(dir, e.file))),
      );
      // A map that is not shipped is dropped from its entry; the recording still opens.
      const tidy = kept.map((e) => {
        if (e.map === undefined) return e;
        const shipped =
          typeof e.map === "string" && (hosted || existsSync(join(dir, e.map)));
        if (shipped) return e;
        const { map: _map, map_sha256: _sha, ...rest } = e;
        return rest;
      });
      writeFileSync(index, `${JSON.stringify(tidy, null, 2)}\n`);
    },
  };
}
