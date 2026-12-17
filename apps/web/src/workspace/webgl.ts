const cached: { plain?: boolean; fast?: boolean } = {};

function probe(attrs?: WebGLContextAttributes): boolean {
  try {
    const gl = document.createElement("canvas").getContext("webgl2", attrs);
    // Release the probe context so it does not count against the browser's context limit.
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
    return gl != null;
  } catch {
    return false;
  }
}

/** Whether WebGL2 is available at all. Probed once with a throwaway canvas, then cached. */
export function hasWebGL2(): boolean {
  return (cached.plain ??= probe());
}

/**
 * Whether WebGL2 runs without a major performance caveat (not a software
 * rasteriser). Decides only the default view; Brain stays selectable
 * whenever `hasWebGL2()` is true.
 */
export function hasFastWebGL2(): boolean {
  return (cached.fast ??=
    hasWebGL2() && probe({ failIfMajorPerformanceCaveat: true }));
}

/** Test hook: forget the cached probe results. */
export function resetWebGL2Cache(): void {
  delete cached.plain;
  delete cached.fast;
}
