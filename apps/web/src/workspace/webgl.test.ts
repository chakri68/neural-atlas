import { afterEach, describe, expect, it, vi } from "vitest";
import { hasFastWebGL2, hasWebGL2, resetWebGL2Cache } from "./webgl";

afterEach(() => {
  vi.restoreAllMocks();
  resetWebGL2Cache();
});

/** Fakes getContext: plain WebGL2 works; with the caveat flag only if `fast`. */
function fakeGl(fast: boolean) {
  return vi
    .spyOn(HTMLCanvasElement.prototype, "getContext")
    .mockImplementation(((type: string, attrs?: WebGLContextAttributes) => {
      if (type !== "webgl2") return null;
      if (attrs?.failIfMajorPerformanceCaveat && !fast) return null;
      return { getExtension: () => null } as unknown as WebGL2RenderingContext;
    }) as typeof HTMLCanvasElement.prototype.getContext);
}

describe("WebGL2 probes", () => {
  it("software WebGL2: selectable, but not fast", () => {
    fakeGl(false);
    expect(hasWebGL2()).toBe(true);
    expect(hasFastWebGL2()).toBe(false);
  });
  it("hardware WebGL2: both", () => {
    const spy = fakeGl(true);
    expect(hasFastWebGL2()).toBe(true);
    const calls = spy.mock.calls as unknown as [
      string,
      WebGLContextAttributes?,
    ][];
    expect(calls.some((c) => c[1]?.failIfMajorPerformanceCaveat)).toBe(true);
    expect(hasWebGL2()).toBe(true);
  });
});
