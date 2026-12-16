import { createReadStream, existsSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { Plugin } from "vite";

const CAPTURES = fileURLToPath(
  new URL("../../captures/gemma-3-1b-natlas/", import.meta.url),
);

/**
 * Dev server only: serves the git-ignored real captures under /examples/ (the bundled fixture
 * and index.json come from public/). In production they are hosted at VITE_EXAMPLES_BASE.
 */
export function devExamplesPlugin(): Plugin {
  return {
    name: "natlas-dev-examples",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use("/examples/", (req, res, next) => {
        let name: string;
        try {
          name = decodeURIComponent(
            (req.url ?? "").split("?")[0] ?? "",
          ).replace(/^\//, "");
        } catch {
          res.statusCode = 400;
          res.end("Bad request");
          return;
        }
        if (!/^[\w.-]+\.natlas$/.test(name)) return next();
        const file = resolve(CAPTURES, name);
        if (!existsSync(file) || !statSync(file).isFile()) return next();
        res.setHeader("Content-Type", "application/octet-stream");
        res.setHeader("Content-Length", String(statSync(file).size));
        const stream = createReadStream(file);
        stream.on("error", () => {
          if (!res.headersSent) res.statusCode = 500;
          res.destroy();
        });
        stream.pipe(res);
      });
    },
  };
}
