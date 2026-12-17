import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const webgl = vi.hoisted(() => ({ ok: false }));

vi.mock("../atlas/AtlasCanvas", () => ({
  AtlasCanvas: (p: {
    view: string;
    active?: boolean;
    position: number;
    selection: unknown;
    onSelect: (c: unknown) => void;
    onHover: (c: unknown) => void;
    insets?: unknown;
  }) => (
    <div
      data-testid="canvas"
      data-view={p.view}
      data-active={String(p.active)}
      data-position={p.position}
      data-selection={JSON.stringify(p.selection)}
      data-insets={JSON.stringify(p.insets)}
    >
      <button onClick={() => p.onSelect({ layer: 0, unit: 5 })}>
        pick-unit
      </button>
      <button
        onClick={() => p.onHover({ layer: 0, unit: 5, notRecorded: true })}
      >
        hover-unrecorded
      </button>
    </div>
  ),
}));

vi.mock("./webgl", () => ({
  hasWebGL2: () => webgl.ok,
  hasFastWebGL2: () => webgl.ok,
}));

// jsdom has no WebGL2: a real BrainCanvas would fall back and switch to the overview.
vi.mock("../brain/BrainCanvas", () => ({
  BrainCanvas: (p: { active: boolean }) => (
    <div data-testid="brain" data-active={String(p.active)} />
  ),
}));

import { Workspace } from "./Workspace";
import { fakeProvider, fakeSummary } from "./testing";

const summary = fakeSummary();
const source = { blob: new Blob(["x"]), name: "tiny.natlas" };
const pos = () => Number(screen.getByTestId("canvas").dataset.position);
const mount = (provider = fakeProvider()) =>
  render(<Workspace provider={provider} summary={summary} source={source} />);

beforeEach(() => {
  window.localStorage.clear();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("Workspace brain view", () => {
  it("opens in brain with the engine inactive and fed the last atlas view", () => {
    webgl.ok = true;
    mount();
    const c = screen.getByTestId("canvas");
    expect(c.dataset.view).toBe("overview");
    expect(c.dataset.active).toBe("false");
    expect(document.querySelector("[data-brain-slot]")).not.toBeNull();
    expect(screen.getByTestId("brain").dataset.active).toBe("true");
    expect(screen.getByTestId("legend-note").textContent).toBe(
      "Colours match the Neurons view; quiet and far-side dots are fainter.",
    );
    fireEvent.keyDown(window, { key: "3" });
    expect(c.dataset.view).toBe("units");
    expect(c.dataset.active).toBe("true");
    // Both stay mounted: the brain is hidden, not unmounted.
    expect(screen.getByTestId("brain").dataset.active).toBe("false");
    expect(screen.queryByTestId("legend-note")).toBeNull();
    fireEvent.keyDown(window, { key: "1" });
    expect(c.dataset.view).toBe("units");
    expect(c.dataset.active).toBe("false");
    webgl.ok = false;
  });
});

describe("Workspace", () => {
  it("starts in the overview with the first generated token's column selected", () => {
    mount();
    expect(pos()).toBe(10);
    expect(screen.getByTestId("canvas").dataset.view).toBe("overview");
    expect(JSON.parse(screen.getByTestId("canvas").dataset.selection!)).toEqual(
      {
        layer: 0,
        position: 10,
      },
    );
    expect(
      screen
        .getByRole("button", { name: /Token 10:\s+India/ })
        .getAttribute("aria-pressed"),
    ).toBe("true");
  });

  it("passes fit insets for the notice, legend row and minimap", () => {
    mount();
    const ins = () =>
      JSON.parse(screen.getByTestId("canvas").dataset.insets!) as Record<
        string,
        number
      >;
    expect(ins().top).toBeGreaterThan(0);
    expect(ins().bottom).toBeGreaterThan(0);
    expect(ins().right).toBeGreaterThan(0);
    fireEvent.click(screen.getByRole("button", { name: "Dismiss notice" }));
    expect(ins().top).toBe(0);
    expect(ins().bottom).toBeGreaterThan(0);
  });

  it("shows the notice until dismissed, then keeps it dismissed", () => {
    const first = mount();
    expect(
      screen.getByText(
        "Shows recorded activations, not explanations or causes.",
      ),
    ).toBeTruthy();
    first.unmount();
    const second = mount();
    expect(screen.getByText(/Shows recorded activations/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Dismiss notice" }));
    expect(screen.queryByText(/Shows recorded activations/)).toBeNull();
    second.unmount();
    mount();
    expect(screen.queryByText(/Shows recorded activations/)).toBeNull();
  });

  it("Space on a focused button activates it instead of toggling playback", () => {
    mount();
    const tok = screen.getByRole("button", { name: /Token 12:\s+Delhi/ });
    tok.focus();
    const notPrevented = fireEvent.keyDown(tok, { key: " " });
    expect(notPrevented).toBe(true);
    expect(screen.getByRole("button", { name: "Play" })).toBeTruthy();
    fireEvent.keyDown(window, { key: " " });
    expect(screen.getByRole("button", { name: "Pause" })).toBeTruthy();
  });

  it("Play at the last token restarts from token 0", () => {
    mount();
    fireEvent.click(screen.getByRole("button", { name: "Token 13: ." }));
    fireEvent.keyDown(window, { key: " " });
    expect(pos()).toBe(0);
    expect(screen.getByRole("button", { name: "Pause" })).toBeTruthy();
  });

  it("plays at 4 tokens/s and stops at the last token", () => {
    vi.useFakeTimers();
    mount();
    fireEvent.keyDown(window, { key: " " });
    act(() => vi.advanceTimersByTime(250));
    expect(pos()).toBe(11);
    act(() => vi.advanceTimersByTime(500));
    expect(pos()).toBe(13);
    act(() => vi.advanceTimersByTime(2000));
    expect(pos()).toBe(13);
    expect(screen.getByRole("button", { name: "Play" })).toBeTruthy();
  });

  it("steps with arrows, clears selection with Esc, toggles view with O", () => {
    mount();
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(pos()).toBe(11);
    fireEvent.keyDown(window, { key: "ArrowLeft" });
    fireEvent.keyDown(window, { key: "ArrowLeft" });
    expect(pos()).toBe(9);
    fireEvent.click(screen.getByText("pick-unit"));
    expect(screen.getByTestId("canvas").dataset.selection).toContain("unit");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.getByTestId("canvas").dataset.selection).toBe("null");
    fireEvent.keyDown(window, { key: "o" });
    expect(screen.getByTestId("canvas").dataset.view).toBe("units");
  });

  it("clamps stepping to the token range", () => {
    mount();
    for (let i = 0; i < 20; i++)
      fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(pos()).toBe(13);
    for (let i = 0; i < 20; i++)
      fireEvent.keyDown(window, { key: "ArrowLeft" });
    expect(pos()).toBe(0);
  });

  it("timeline shows pieces as text with substitutions and raw tooltips", () => {
    const { container } = mount();
    expect(container.querySelector("script")).toBeNull();
    const btn = screen.getByRole("button", {
      name: "Token 5: <script>alert(1)</script>",
    });
    expect(btn.getAttribute("title")).toContain("<script>alert(1)</script>");
    expect(
      screen.getByRole("button", { name: /Token 3:\s+What/ }),
    ).toBeTruthy();
    expect(screen.getByText("␣What")).toBeTruthy();
    expect(screen.getByRole("button", { name: /^Token 4:/ })).toBeTruthy();
    expect(screen.getByText("⏎")).toBeTruthy();
    expect(screen.getByText("Reading your prompt")).toBeTruthy();
    expect(screen.getByText("Generating")).toBeTruthy();
    expect(screen.getByText("Token 10 / 13")).toBeTruthy();
  });

  it("clicking the unrecorded token shows Not recorded, not a value", async () => {
    mount();
    fireEvent.click(screen.getByText("pick-unit"));
    fireEvent.click(screen.getByRole("button", { name: "Token 13: ." }));
    expect(pos()).toBe(13);
    expect(screen.getAllByText("Not recorded").length).toBeGreaterThan(0);
    expect(screen.queryByTestId("value")).toBeNull();
  });

  it("hover card says Not recorded for an unrecorded cell", () => {
    mount();
    fireEvent.click(screen.getByText("hover-unrecorded"));
    expect(
      within(screen.getByRole("tooltip")).getByText("Not recorded"),
    ).toBeTruthy();
  });

  it("shows verification progress then Verified", async () => {
    let done!: () => void;
    const provider = fakeProvider({
      verify: () => new Promise<void>((r) => (done = r)),
    });
    mount(provider);
    expect(screen.getByText(/Verifying/)).toBeTruthy();
    await act(async () => done());
    await waitFor(() => expect(screen.getByText("Verified")).toBeTruthy());
  });

  it("ignores an AbortError from verification (the provider was closed)", async () => {
    const onError = vi.fn();
    const provider = fakeProvider({
      verify: () =>
        Promise.reject(
          new DOMException("TraceProvider is closed", "AbortError"),
        ),
    });
    render(
      <Workspace
        provider={provider}
        summary={summary}
        source={source}
        onError={onError}
      />,
    );
    await act(async () => {});
    expect(onError).not.toHaveBeenCalled();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("lab recordings show the privacy note before the first Export only", () => {
    const click = vi.fn();
    const orig = HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click = click;
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:x");
    try {
      render(
        <Workspace
          provider={fakeProvider()}
          summary={summary}
          source={source}
          fromLab
        />,
      );
      fireEvent.click(screen.getByRole("button", { name: "Export" }));
      expect(screen.getByRole("note").textContent).toContain(
        "Think before you share the file.",
      );
      expect(click).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole("button", { name: "Export anyway" }));
      expect(click).toHaveBeenCalledTimes(1);
      expect(screen.queryByRole("note")).toBeNull();
      fireEvent.click(screen.getByRole("button", { name: "Export" }));
      expect(click).toHaveBeenCalledTimes(2);
      expect(screen.queryByRole("note")).toBeNull();
    } finally {
      HTMLAnchorElement.prototype.click = orig;
      vi.restoreAllMocks();
    }
  });

  it("collapses the sidebars", () => {
    mount();
    expect(
      screen.getByRole("complementary", { name: "Model navigator" }),
    ).toBeTruthy();
    fireEvent.click(
      screen.getByRole("button", { name: "Hide model navigator" }),
    );
    expect(
      screen.queryByRole("complementary", { name: "Model navigator" }),
    ).toBeNull();
  });
});
