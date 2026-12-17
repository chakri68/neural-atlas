import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../app/motion", () => ({
  prefersReducedMotion: () => false,
  withViewTransition: vi.fn((update: () => void) => update()),
}));

import { withViewTransition } from "../app/motion";
import { hasWebGL2 } from "./webgl";
import { fakeSummary } from "./testing";
import { createWorkspaceStore } from "./store";

vi.mock("./webgl", () => ({ hasWebGL2: vi.fn(() => true) }));
const gl = vi.mocked(hasWebGL2);
const wvt = vi.mocked(withViewTransition);

beforeEach(() => {
  wvt.mockClear();
  window.localStorage.clear();
  gl.mockReturnValue(true);
});

describe("views", () => {
  it("defaults to brain with WebGL2, else overview", () => {
    expect(createWorkspaceStore(fakeSummary()).getState().view).toBe("brain");
    gl.mockReturnValue(false);
    expect(createWorkspaceStore(fakeSummary()).getState().view).toBe(
      "overview",
    );
  });

  it("setView goes through withViewTransition and clears hover", () => {
    const store = createWorkspaceStore(fakeSummary());
    store.getState().setHover({ layer: 0, unit: 1 });
    store.getState().setView("units");
    expect(wvt).toHaveBeenCalledTimes(1);
    expect(store.getState().view).toBe("units");
    expect(store.getState().hover).toBeNull();
  });

  it("toggleView: brain -> overview -> units -> overview", () => {
    const st = createWorkspaceStore(fakeSummary());
    const seq: string[] = [];
    for (let i = 0; i < 3; i++) {
      st.getState().toggleView();
      seq.push(st.getState().view);
    }
    expect(seq).toEqual(["overview", "units", "overview"]);
  });

  it("atlasView never becomes brain and survives a brain visit", () => {
    const st = createWorkspaceStore(fakeSummary());
    st.getState().setView("units");
    st.getState().setView("brain");
    expect(st.getState().atlasView).toBe("units");
    st.getState().setView("overview");
    expect(st.getState().atlasView).toBe("overview");
  });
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
