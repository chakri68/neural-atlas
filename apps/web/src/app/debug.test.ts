import { afterEach, describe, expect, it } from "vitest";
import { countWorker, installDebug, liveWorkerCount } from "./debug";

afterEach(() => {
  delete window.__naDebug;
});

describe("debug hook", () => {
  it("counts workers up and down", () => {
    installDebug();
    const base = window.__naDebug!.workers();
    countWorker(1);
    countWorker(1);
    expect(window.__naDebug!.workers()).toBe(base + 2);
    countWorker(-1);
    countWorker(-1);
    expect(liveWorkerCount()).toBe(base);
  });
});
