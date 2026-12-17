import { tmpdir } from "node:os";
import { join } from "node:path";

export const LAB_PORT = 8799;
export const LAB_URL = `http://127.0.0.1:${LAB_PORT}/`;
/** Scratch folders for the lab e2e (recreated by `lab-server.mjs` on every start). */
export const LAB_TMP = join(tmpdir(), "neural-atlas-lab-e2e");
export const LAB_MODELS = join(LAB_TMP, "models");
export const LAB_OUT = join(LAB_TMP, "out");
export const LAB_HF_CACHE = join(LAB_TMP, "hf-cache");
