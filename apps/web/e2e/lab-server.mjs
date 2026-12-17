// Starts the real local lab for the e2e run: a tiny offline model, an empty hub cache,
// a temp recordings folder. Waits for the static build (made by the preview server) first.
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const PORT = 8799;
const TMP = join(tmpdir(), "neural-atlas-lab-e2e");
const python = resolve(import.meta.dirname, "../../../python");
const dist = resolve(import.meta.dirname, "../dist");

for (let i = 0; i < 1800 && !existsSync(join(dist, "index.html")); i++) {
  await new Promise((r) => setTimeout(r, 100));
}
// The preview server starts only after `vite build` finished; wait for its port.
for (let i = 0; i < 1800; i++) {
  try {
    await fetch("http://127.0.0.1:4173/");
    break;
  } catch {
    await new Promise((r) => setTimeout(r, 100));
  }
}

rmSync(TMP, { recursive: true, force: true });
for (const d of ["models", "out", "hf-cache"])
  mkdirSync(join(TMP, d), { recursive: true });
const env = {
  ...process.env,
  HF_HUB_CACHE: join(TMP, "hf-cache"),
  HF_HUB_OFFLINE: "1",
};
// Test-only: slows each generated token so streaming and Cancel are observable on a tiny model.
const serveEnv = { ...env, NEURAL_ATLAS_TEST_TOKEN_DELAY_MS: "60" };
const made = spawnSync(
  "uv",
  ["run", "python", "scripts/make_lab_e2e_model.py", join(TMP, "models")],
  { cwd: python, env, stdio: "inherit" },
);
if (made.status !== 0) process.exit(made.status ?? 1);

const child = spawn(
  "uv",
  [
    "run",
    "neural-atlas",
    "serve",
    "--port",
    String(PORT),
    "--models-root",
    join(TMP, "models"),
    "--out-dir",
    join(TMP, "out"),
    "--ui",
    dist,
  ],
  { cwd: python, env: serveEnv, stdio: "inherit" },
);
for (const sig of ["SIGTERM", "SIGINT", "SIGHUP"])
  process.on(sig, () => child.kill("SIGTERM"));
child.on("exit", (code) => process.exit(code ?? 0));
