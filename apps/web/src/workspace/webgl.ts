let cached: boolean | undefined;

/** Whether WebGL2 is available. Probed once with a throwaway canvas, then cached. */
export function hasWebGL2(): boolean {
  if (cached !== undefined) return cached;
  let ok = false;
  try {
    const gl = document.createElement("canvas").getContext("webgl2");
    ok = gl != null;
    // Release the probe context so it does not count against the browser's context limit.
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
  } catch {
    ok = false;
  }
  cached = ok;
  return ok;
}

/** Test hook: forget the cached probe result. */
export function resetWebGL2Cache(): void {
  cached = undefined;
}
