import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { fakeProvider, fakeSummary } from "../workspace/testing";
import { BrainCanvas, WEBGL2_MESSAGE } from "./BrainCanvas";

afterEach(cleanup);

const props = (active: boolean, onUnavailable = vi.fn()) => ({
  provider: fakeProvider(),
  summary: fakeSummary(),
  kind: "mlp.intermediate",
  active,
  position: 3,
  transform: "symlog" as const,
  palette: "sequential" as const,
  scaleMode: "layer" as const,
  dimTemplates: false,
  selection: null,
  cameraCommand: null,
  onHover: vi.fn(),
  onSelect: vi.fn(),
  onOpenNeuron: vi.fn(),
  onOpenLayer: vi.fn(),
  onUnavailable,
});

describe("BrainCanvas", () => {
  it("builds nothing while hidden", () => {
    const onUnavailable = vi.fn();
    render(<BrainCanvas {...props(false, onUnavailable)} />);
    expect(onUnavailable).not.toHaveBeenCalled();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("without WebGL2, says so and asks for another view", () => {
    const onUnavailable = vi.fn();
    const r = render(<BrainCanvas {...props(false, onUnavailable)} />);
    r.rerender(<BrainCanvas {...props(true, onUnavailable)} />);
    expect(screen.getByRole("alert").textContent).toBe(WEBGL2_MESSAGE);
    expect(WEBGL2_MESSAGE).toBe("Brain view needs WebGL2.");
    expect(onUnavailable).toHaveBeenCalledTimes(1);
  });
});
