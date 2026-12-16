import { createReadStream, existsSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { Plugin } from "vite";

const FIXTURES = fileURLToPath(
  new URL("../../examples/fixtures/", import.meta.url),
);

/** Dev server only: serves examples/fixtures/*.natlas under /__dev/fixtures/ for the atlas harness. */
export function devFixturesPlugin(): Plugin {
  return {
    name: "natlas-dev-fixtures",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use("/__dev/fixtures/", (req, res, next) => {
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
        const file = resolve(FIXTURES, name);
        if (!existsSync(file)) return next();
        res.setHeader("Content-Type", "application/octet-stream");
        res.setHeader("Content-Length", String(statSync(file).size));
        createReadStream(file).pipe(res);
      });
    },
  };
}
