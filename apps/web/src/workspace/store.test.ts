import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../app/motion", () => ({
  prefersReducedMotion: () => false,
  withViewTransition: vi.fn((update: () => void) => update()),
}));

import { withViewTransition } from "../app/motion";
import { hasFastWebGL2 } from "./webgl";
import { fakeSummary } from "./testing";
import { createWorkspaceStore } from "./store";

vi.mock("./webgl", () => ({
  hasWebGL2: vi.fn(() => true),
  hasFastWebGL2: vi.fn(() => true),
}));
const gl = vi.mocked(hasFastWebGL2);
const wvt = vi.mocked(withViewTransition);

beforeEach(() => {
  wvt.mockClear();
  window.localStorage.clear();
  gl.mockReturnValue(true);
});

describe("views", () => {
  it("defaults to brain with hardware WebGL2, else overview", () => {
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

describe("rapid view requests converge on the last one", () => {
  const defer = () => {
    const q: (() => void)[] = [];
    wvt.mockImplementation((u: () => void) => void q.push(u));
    return q;
  };
  afterEach(() => wvt.mockImplementation((u: () => void) => u()));

  it("2 then 3 ends on Neurons whatever order the callbacks run", () => {
    for (const reverse of [false, true]) {
      const q = defer();
      const st = createWorkspaceStore(fakeSummary());
      st.getState().setView("overview");
      st.getState().setView("units");
      (reverse ? q.reverse() : q).forEach((f) => f());
      expect(st.getState().view).toBe("units");
    }
  });

  it("O then a digit converges on the digit; digit then O on the toggle", () => {
    let q = defer();
    let st = createWorkspaceStore(fakeSummary());
    st.getState().toggleView();
    st.getState().setView("units");
    q.reverse().forEach((f) => f());
    expect(st.getState().view).toBe("units");
    q = defer();
    st = createWorkspaceStore(fakeSummary());
    st.getState().setView("units");
    st.getState().toggleView();
    q.forEach((f) => f());
    expect(st.getState().view).toBe("overview");
  });
});

describe("camera commands in Brain", () => {
  it("a focus switches to Neurons and posts the command with the view", () => {
    const st = createWorkspaceStore(fakeSummary());
    expect(st.getState().view).toBe("brain");
    st.getState().camCommand("focus", { layer: 1, unit: 0 });
    expect(st.getState().view).toBe("units");
    expect(st.getState().camera?.type).toBe("focus");
  });
  it("Brain to Neurons with a selected unit focuses it in the same transition", () => {
    const st = createWorkspaceStore(fakeSummary());
    st.getState().select({ layer: 1, unit: 7 });
    wvt.mockClear();
    st.getState().setView("units");
    expect(wvt).toHaveBeenCalledTimes(1);
    expect(st.getState().view).toBe("units");
    expect(st.getState().camera).toMatchObject({
      type: "focus",
      target: { layer: 1, unit: 7 },
    });
  });
  it("no focus when the selection is a column or the switch is not from Brain", () => {
    const st = createWorkspaceStore(fakeSummary());
    st.getState().setView("units");
    expect(st.getState().camera).toBeNull();
    st.getState().select({ layer: 1, unit: 7 });
    st.getState().setView("overview");
    st.getState().setView("units");
    expect(st.getState().camera).toBeNull();
  });
  it("fit and zoom stay in Brain", () => {
    const st = createWorkspaceStore(fakeSummary());
    st.getState().camCommand("zoomIn");
    expect(st.getState().view).toBe("brain");
  });
});
