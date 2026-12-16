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

vi.mock("../atlas/AtlasCanvas", () => ({
  AtlasCanvas: (p: {
    view: string;
    position: number;
    selection: unknown;
    onSelect: (c: unknown) => void;
    onHover: (c: unknown) => void;
  }) => (
    <div
      data-testid="canvas"
      data-view={p.view}
      data-position={p.position}
      data-selection={JSON.stringify(p.selection)}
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

describe("Workspace", () => {
  it("starts on the first generated token in the units view", () => {
    mount();
    expect(pos()).toBe(10);
    expect(screen.getByTestId("canvas").dataset.view).toBe("units");
    expect(
      screen
        .getByRole("button", { name: /India/ })
        .getAttribute("aria-pressed"),
    ).toBe("true");
  });

  it("shows the notice once and keeps it dismissed", () => {
    const first = mount();
    expect(
      screen.getByText(
        "Shows recorded activations, not explanations or causes.",
      ),
    ).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Dismiss notice" }));
    expect(screen.queryByText(/Shows recorded activations/)).toBeNull();
    first.unmount();
    mount();
    expect(screen.queryByText(/Shows recorded activations/)).toBeNull();
  });

  it("does not repeat the notice after it was shown but never dismissed", () => {
    const first = mount();
    first.unmount();
    mount();
    expect(screen.queryByText(/Shows recorded activations/)).toBeNull();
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
    expect(screen.getByTestId("canvas").dataset.view).toBe("overview");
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
      name: "<script>alert(1)</script>",
    });
    expect(btn.getAttribute("title")).toContain("<script>alert(1)</script>");
    expect(screen.getByRole("button", { name: "␣What" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "⏎" })).toBeTruthy();
    expect(screen.getByText("Reading your prompt")).toBeTruthy();
    expect(screen.getByText("Generating")).toBeTruthy();
    expect(screen.getByText("Token 10 / 13")).toBeTruthy();
  });

  it("clicking the unrecorded token shows Not recorded, not a value", async () => {
    mount();
    fireEvent.click(screen.getByText("pick-unit"));
    fireEvent.click(screen.getByRole("button", { name: "." }));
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
