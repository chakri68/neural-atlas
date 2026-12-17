import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { HoverCard } from "./HoverCard";
import { fakeProvider, fakeSummary } from "./testing";
import { testMap } from "../brain/testMap";

afterEach(cleanup);

describe("HoverCard", () => {
  it("says a pooled cell is the largest |value| of N neurons and shows no single value", () => {
    const provider = fakeProvider();
    render(
      <HoverCard
        provider={provider}
        summary={fakeSummary()}
        kind="mlp.intermediate"
        position={3}
        hover={{ layer: 0, unit: 5, pooled: 16 }}
      />,
    );
    const tip = screen.getByRole("tooltip");
    expect(tip.textContent).toContain(
      "Pooled cell · largest |value| of 16 neurons",
    );
    expect(tip.textContent).not.toContain("2.480");
    expect(tip.textContent).not.toContain("neuron 5");
    expect(provider.getActivation).not.toHaveBeenCalled();
  });

  it("still shows the single unit value at full resolution", async () => {
    render(
      <HoverCard
        provider={fakeProvider()}
        summary={fakeSummary()}
        kind="mlp.intermediate"
        position={3}
        hover={{ layer: 0, unit: 5 }}
      />,
    );
    expect(await screen.findByText("+2.480")).toBeTruthy();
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

describe("HoverCard with a map", () => {
  it("adds Part: <name> and Block NN for a neuron", () => {
    render(
      <HoverCard
        provider={fakeProvider()}
        summary={fakeSummary()}
        kind="mlp.intermediate"
        position={3}
        hover={{ layer: 1, unit: 20 }}
        map={partMap()}
      />,
    );
    const tip = screen.getByRole("tooltip");
    expect(screen.getByText("Part: auto: part 1")).toBeTruthy();
    expect(screen.getByText("Block 01")).toBeTruthy();
    expect(tip.textContent).toContain("Part: auto: part 1");
  });

  it("adds nothing without a map", () => {
    render(
      <HoverCard
        provider={fakeProvider()}
        summary={fakeSummary()}
        kind="mlp.intermediate"
        position={3}
        hover={{ layer: 1, unit: 20 }}
      />,
    );
    expect(screen.getByRole("tooltip").textContent).not.toContain("Part:");
  });
});
