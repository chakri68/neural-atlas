import { createHash } from "node:crypto";
import { afterEach, describe, expect, it, vi } from "vitest";
import { sha256, sha256Fallback } from "./sha256";

const node = (b: Uint8Array) => createHash("sha256").update(b).digest("hex");

function bytes(n: number, seed = 1): Uint8Array {
  const out = new Uint8Array(n);
  let x = seed;
  for (let i = 0; i < n; i++) {
    x = (x * 1103515245 + 12345) >>> 0;
    out[i] = x >>> 24;
  }
  return out;
}

describe("sha256", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("fallback matches node for padding edge cases and larger inputs", () => {
    for (const n of [0, 1, 3, 55, 56, 63, 64, 65, 119, 120, 1000, 1 << 16])
      expect(sha256Fallback(bytes(n, n + 7))).toBe(node(bytes(n, n + 7)));
    expect(sha256Fallback(new TextEncoder().encode("abc"))).toBe(
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
  });

  it("works on insecure origins where crypto.subtle is missing", async () => {
    vi.stubGlobal("crypto", { getRandomValues: crypto.getRandomValues });
    const data = bytes(5000);
    await expect(sha256(data)).resolves.toBe(node(data));
  });
});
