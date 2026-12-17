import { describe, expect, it, vi } from "vitest";
import { handleKey } from "./keyboard";
import type { WorkspaceStore } from "./store";

vi.mock("./webgl", () => ({
  hasWebGL2: () => true,
  hasFastWebGL2: () => true,
}));

const fakeStore = () => {
  const state = { setView: vi.fn(), toggleView: vi.fn() };
  return {
    state,
    store: { getState: () => state } as unknown as WorkspaceStore,
  };
};
const key = (k: string, target?: EventTarget): KeyboardEvent => {
  const e = new KeyboardEvent("keydown", { key: k });
  if (target) Object.defineProperty(e, "target", { value: target });
  return e;
};

describe("view shortcuts", () => {
  it("1/2/3 select Brain, Layers, Neurons; O toggles", () => {
    const { state, store } = fakeStore();
    handleKey(key("1"), store);
    handleKey(key("2"), store);
    handleKey(key("3"), store);
    expect(state.setView.mock.calls).toEqual([
      ["brain"],
      ["overview"],
      ["units"],
    ]);
    handleKey(key("o"), store);
    expect(state.toggleView).toHaveBeenCalledTimes(1);
  });

  it("ignores keys while typing in an input", () => {
    const { state, store } = fakeStore();
    const input = document.createElement("input");
    expect(handleKey(key("2", input), store)).toBe(false);
    expect(state.setView).not.toHaveBeenCalled();
  });
});
