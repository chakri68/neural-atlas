import { afterEach, describe, expect, it, vi } from "vitest";
import { prefersReducedMotion, withViewTransition } from "./motion";

const stubMedia = (matches: boolean) =>
  vi.stubGlobal(
    "matchMedia",
    vi.fn(() => ({ matches })),
  );

const doc = document as unknown as Record<string, unknown>;

afterEach(() => {
  vi.unstubAllGlobals();
  delete doc.startViewTransition;
});

describe("prefersReducedMotion", () => {
  it("reflects matchMedia on every call", () => {
    stubMedia(false);
    expect(prefersReducedMotion()).toBe(false);
    stubMedia(true);
    expect(prefersReducedMotion()).toBe(true);
  });

  it("is false without matchMedia", () => {
    vi.stubGlobal("matchMedia", undefined);
    expect(prefersReducedMotion()).toBe(false);
  });
});

describe("withViewTransition", () => {
  it("calls update directly when the API is missing", () => {
    stubMedia(false);
    const update = vi.fn();
    withViewTransition(update);
    expect(update).toHaveBeenCalledTimes(1);
  });

  it("calls update directly under reduced motion", () => {
    stubMedia(true);
    const start = vi.fn();
    doc.startViewTransition = start;
    const update = vi.fn();
    withViewTransition(update);
    expect(update).toHaveBeenCalledTimes(1);
    expect(start).not.toHaveBeenCalled();
  });

  it("uses startViewTransition when allowed", () => {
    stubMedia(false);
    const start = vi.fn((cb: () => void) => {
      cb();
      return {
        ready: Promise.resolve(),
        finished: Promise.resolve(),
        updateCallbackDone: Promise.resolve(),
      };
    });
    doc.startViewTransition = start;
    const update = vi.fn();
    withViewTransition(update);
    expect(start).toHaveBeenCalledTimes(1);
    expect(update).toHaveBeenCalledTimes(1);
  });

  it("applies a second update directly while one runs", async () => {
    stubMedia(false);
    let finish!: () => void;
    const finished = new Promise<void>((r) => (finish = r));
    const start = vi.fn(() => ({
      ready: Promise.resolve(),
      finished,
      updateCallbackDone: Promise.resolve(),
    }));
    doc.startViewTransition = start;
    withViewTransition(vi.fn());
    const second = vi.fn();
    withViewTransition(second);
    expect(second).toHaveBeenCalledTimes(1);
    expect(start).toHaveBeenCalledTimes(1);
    finish();
    await finished;
    await Promise.resolve();
    withViewTransition(vi.fn());
    expect(start).toHaveBeenCalledTimes(2);
  });

  it("swallows rejected transition promises", async () => {
    stubMedia(false);
    const err = () => Promise.reject(new DOMException("x", "AbortError"));
    doc.startViewTransition = vi.fn(() => ({
      ready: err(),
      finished: err(),
      updateCallbackDone: err(),
    }));
    const seen: unknown[] = [];
    const onRej = (e: unknown) => seen.push(e);
    process.on("unhandledRejection", onRej);
    withViewTransition(vi.fn());
    await new Promise((r) => setTimeout(r, 20));
    process.off("unhandledRejection", onRej);
    expect(seen).toEqual([]);
    // finished settled, so the next call may start a transition again
    withViewTransition(vi.fn());
    expect(
      (doc.startViewTransition as ReturnType<typeof vi.fn>).mock.calls.length,
    ).toBe(2);
  });
});
