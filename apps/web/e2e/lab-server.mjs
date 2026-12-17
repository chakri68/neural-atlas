// Starts the real local lab for the e2e run: a tiny offline model, an empty hub cache,
// a fresh temp recordings folder. Waits for the static build (made by the preview server) first.
import { spawn, spawnSync } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const PORT = 8799;
const python = resolve(import.meta.dirname, "../../../python");
const dist = resolve(import.meta.dirname, "../dist");
const tmpFile = resolve(import.meta.dirname, ".lab-tmp");

const die = (msg) => {
  console.error(`lab-server: ${msg}`);
  process.exit(1);
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

for (let i = 0; i < 1800 && !existsSync(join(dist, "index.html")); i++)
  await sleep(100);
if (!existsSync(join(dist, "index.html")))
  die("apps/web/dist was not built within 180 s");
let up = false;
for (let i = 0; i < 1800 && !up; i++) {
  try {
    await fetch("http://127.0.0.1:4173/");
    up = true;
  } catch {
    await sleep(100);
  }
}
if (!up) die("the preview server on port 4173 did not start within 180 s");

const TMP = mkdtempSync(join(tmpdir(), "neural-atlas-lab-e2e-"));
writeFileSync(tmpFile, TMP);
for (const d of ["models", "out", "hf-cache"]) mkdirSync(join(TMP, d));
const env = {
  ...process.env,
  HF_HUB_CACHE: join(TMP, "hf-cache"),
  HF_HUB_OFFLINE: "1",
};
const made = spawnSync(
  "uv",
  ["run", "python", "scripts/make_lab_e2e_model.py", join(TMP, "models")],
  { cwd: python, env, stdio: "inherit" },
);
if (made.status !== 0) {
  rmSync(TMP, { recursive: true, force: true });
  die("could not create the tiny model");
}

// Test-only: slows each generated token so streaming and Cancel are observable on a tiny model.
// The same delay applies per probe of a map job. The map job uses a 30-prompt probe set so the
// tiny model maps in seconds (the shipped set has 444 prompts).
const serveEnv = {
  ...env,
  NEURAL_ATLAS_TEST_TOKEN_DELAY_MS: "60",
  NEURAL_ATLAS_MAP_PROBES: join(python, "tests/fixtures/mapping-30.json"),
};
// detached: own process group, so the whole uv/python tree can be killed together.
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
  { cwd: python, env: serveEnv, stdio: "inherit", detached: true },
);

let cleaned = false;
const cleanup = () => {
  if (cleaned) return;
  cleaned = true;
  try {
    process.kill(-child.pid, "SIGTERM");
  } catch {
    /* already gone */
  }
  rmSync(TMP, { recursive: true, force: true });
  rmSync(tmpFile, { force: true });
};
for (const sig of ["SIGTERM", "SIGINT", "SIGHUP"]) {
  process.on(sig, () => {
    cleanup();
    process.exit(0);
  });
}
process.on("exit", cleanup);
child.on("exit", (code) => process.exit(code ?? 0));
