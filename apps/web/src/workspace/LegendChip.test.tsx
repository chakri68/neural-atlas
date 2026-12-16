import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { LegendChip } from "./LegendChip";
import { fakeSummary } from "./testing";

afterEach(cleanup);
const summary = fakeSummary();
const base = {
  summary,
  kind: "mlp.intermediate",
  layer: 0,
  view: "units" as const,
};

describe("LegendChip", () => {
  it("shows the exact per-layer strings", () => {
    const { rerender } = render(
      <LegendChip {...base} transform="symlog" shared={false} />,
    );
    expect(
      screen.getByText(
        "Scale: per layer · symlog c = p50 0.0024, top = p99.9 0.028",
      ),
    ).toBeTruthy();
    rerender(<LegendChip {...base} transform="linear" shared={false} />);
    expect(
      screen.getByText("Scale: per layer · linear top = p99 0.019"),
    ).toBeTruthy();
    rerender(<LegendChip {...base} transform="percentile" shared={false} />);
    expect(screen.getByText("Scale: per layer · percentile rank")).toBeTruthy();
  });

  it("says shared with Compare layers on", () => {
    render(<LegendChip {...base} transform="symlog" shared />);
    expect(
      screen.getByText(
        "Scale: shared · symlog c = p50 0.0024, top = p99.9 0.028",
      ),
    ).toBeTruthy();
  });

  it("names the aggregate in the overview", () => {
    render(
      <LegendChip
        {...base}
        view="overview"
        transform="symlog"
        shared={false}
      />,
    );
    expect(screen.getByText(/RMS/)).toBeTruthy();
  });
});
