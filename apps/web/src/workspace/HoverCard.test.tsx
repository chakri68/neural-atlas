import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { HoverCard } from "./HoverCard";
import { fakeProvider, fakeSummary } from "./testing";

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
