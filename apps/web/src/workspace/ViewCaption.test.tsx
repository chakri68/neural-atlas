import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { CAPTIONS, HINTS, ViewCaption } from "./ViewCaption";

beforeEach(() => window.localStorage.clear());
afterEach(cleanup);

describe("ViewCaption", () => {
  it("renders the exact caption per view", () => {
    expect(CAPTIONS.brain).toBe(
      "Illustrative shape. Each dot is a neuron; dots close together behaved alike in this recording. Brightness is the value at the selected token. Drag to turn, scroll to zoom.",
    );
    for (const v of ["brain", "overview", "units"] as const) {
      const { unmount } = render(<ViewCaption view={v} />);
      expect(screen.getByText(CAPTIONS[v])).toBeTruthy();
      expect(screen.getByText(HINTS[v])).toBeTruthy();
      unmount();
    }
  });

  it("remembers a dismissed hint per view", () => {
    const { unmount } = render(<ViewCaption view="overview" />);
    fireEvent.click(
      screen.getByRole("button", { name: "Dismiss hint: Layers" }),
    );
    expect(window.localStorage.getItem("na.hint.overview")).not.toBeNull();
    expect(screen.queryByText(HINTS.overview)).toBeNull();
    unmount();
    render(<ViewCaption view="overview" />);
    expect(screen.queryByText(HINTS.overview)).toBeNull();
    cleanup();
    render(<ViewCaption view="units" />);
    expect(screen.getByText(HINTS.units)).toBeTruthy();
  });
});
