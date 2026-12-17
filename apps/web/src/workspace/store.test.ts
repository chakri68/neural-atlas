import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../app/motion", () => ({
  prefersReducedMotion: () => false,
  withViewTransition: vi.fn((update: () => void) => update()),
}));

import { withViewTransition } from "../app/motion";
import { fakeSummary } from "./testing";
import { createWorkspaceStore } from "./store";

const wvt = vi.mocked(withViewTransition);

beforeEach(() => {
  wvt.mockClear();
  window.localStorage.clear();
});

describe("layout changes go through withViewTransition", () => {
  it("toggleLeft", () => {
    const store = createWorkspaceStore(fakeSummary());
    store.getState().toggleLeft();
    expect(wvt).toHaveBeenCalledTimes(1);
    expect(store.getState().leftOpen).toBe(false);
  });

  it("toggleRight", () => {
    const store = createWorkspaceStore(fakeSummary());
    store.getState().toggleRight();
    expect(wvt).toHaveBeenCalledTimes(1);
    expect(store.getState().rightOpen).toBe(false);
  });

  it("dismissNotice", () => {
    const store = createWorkspaceStore(fakeSummary());
    store.getState().dismissNotice();
    expect(wvt).toHaveBeenCalledTimes(1);
    expect(store.getState().noticeDismissed).toBe(true);
  });
});
