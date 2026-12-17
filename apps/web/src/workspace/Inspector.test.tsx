import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Inspector } from "./Inspector";
import { fakeProvider, fakeSummary } from "./testing";
import { testMap } from "../brain/testMap";

afterEach(cleanup);
const summary = fakeSummary();
const kind = "mlp.intermediate";
const props = (over = {}) => ({
  provider: fakeProvider(),
  summary,
  kind,
  selection: { layer: 1, unit: 7 },
  position: 11,
  metric: "abs" as const,
  transform: "symlog" as const,
  shared: false,
  onGoTo: () => undefined,
  ...over,
});

describe("Inspector", () => {
  it("prompts when nothing is selected", () => {
    render(<Inspector {...props({ selection: null })} />);
    expect(screen.getByText(/Select a neuron/)).toBeTruthy();
  });

  it("shows identity, exact signed value, rank and measurement", async () => {
    render(<Inspector {...props()} />);
    expect(screen.getByText("Block 01 · MLP neuron 7")).toBeTruthy();
    expect(
      screen.getByText(
        "mlp.intermediate[7] · input to model.layers.1.mlp.down_proj",
      ),
    ).toBeTruthy();
    await waitFor(() =>
      expect(screen.getByTestId("value").textContent).toBe("+2.48"),
    );
    expect(screen.getByText("3 of 48")).toBeTruthy();
    expect(
      screen.getByText("Stored as float16 (computed float32)"),
    ).toBeTruthy();
    expect(screen.getByText("13 of 14 tokens")).toBeTruthy();
    expect(
      screen.getByText(/Bright means a large value, not an important one\./),
    ).toBeTruthy();
  });

  it("formats negatives with a true minus and the shortest round-trip digits", async () => {
    const provider = fakeProvider({
      activation: () => ({ value: -0.012345, rank: 1, of: 48 }),
    });
    render(<Inspector {...props({ provider })} />);
    await waitFor(() =>
      expect(screen.getByTestId("value").textContent).toBe("−0.012345"),
    );
  });

  it("flags rank 0 as non-finite", async () => {
    const provider = fakeProvider({
      activation: () => ({ value: NaN, rank: 0, of: 48 }),
    });
    render(<Inspector {...props({ provider })} />);
    const el = await screen.findByText("non-finite", {
      selector: "[data-testid=rank]",
    });
    expect(el.getAttribute("class")).toContain("warn");
  });

  it("shows Not recorded and no number at the unrecorded position", async () => {
    const provider = fakeProvider();
    render(<Inspector {...props({ provider, position: 13 })} />);
    expect(screen.getAllByText("Not recorded").length).toBeGreaterThan(0);
    expect(screen.queryByTestId("value")).toBeNull();
    expect(provider.getActivation).not.toHaveBeenCalled();
  });

  it("draws a hatched bar for the unrecorded position and goes to the peak", async () => {
    const onGoTo = vi.fn();
    const history = {
      values: [0.1, -0.5, 2.48, 0.3, null, 1, 0, 0, 0, 0, 0, 0, 0, null],
    };
    render(
      <Inspector {...props({ onGoTo, provider: fakeProvider({ history }) })} />,
    );
    const bars = await screen.findAllByTestId("hist-bar");
    expect(bars).toHaveLength(14);
    expect(bars[13]!.getAttribute("data-state")).toBe("not-recorded");
    expect(bars[13]!.getAttribute("fill")).toContain("url(#");
    fireEvent.click(screen.getByRole("button", { name: /Go to peak/ }));
    expect(onGoTo).toHaveBeenCalledWith(2);
  });

  it("renders pieces as text", async () => {
    const { container } = render(<Inspector {...props({ position: 5 })} />);
    await screen.findByTestId("value");
    expect(container.querySelector("script")).toBeNull();
    expect(container.textContent).toContain("<script>alert(1)</script>");
  });
});

const partMap = () =>
  testMap({
    widths: [48, 48],
    k: 2,
    partOf: (i) => (i < 60 ? 0 : 1),
    confidence: () => 0.82,
    probeCount: 444,
    parts: { 0: { name: "Dates", reviewed: true } },
  });

describe("Inspector with a map", () => {
  it("shows Part: <name> (confidence 0.82) for the selected neuron", () => {
    render(
      <Inspector
        {...props({ selection: { layer: 0, unit: 7 }, map: partMap() })}
      />,
    );
    expect(screen.getByText("Part: Dates (confidence 0.82)")).toBeTruthy();
  });

  it("shows no part line without a map", () => {
    render(<Inspector {...props()} />);
    expect(screen.queryByText(/^Part: /)).toBeNull();
  });
});
