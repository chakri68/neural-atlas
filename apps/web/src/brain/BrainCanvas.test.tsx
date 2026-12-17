import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { TraceProvider, TraceSummary } from "../trace/provider";
import { fakeSummary } from "../workspace/testing";

/** A fake renderer: throws "webgl2" unless `gl.ok`; counts constructions. */
const gl = vi.hoisted(() => ({ ok: false, built: 0 }));
vi.mock("./renderer", () => ({
  BrainRenderer: class {
    maxPoints = 2048 * 16384;
    constructor() {
      if (!gl.ok) throw new Error("webgl2");
      gl.built++;
    }
    setPositions() {}
    setColours() {}
    setGrey() {}
    setHighlight() {}
    render() {
      return false;
    }
    resize() {}
    destroy() {}
  },
}));

import {
  BrainCanvas,
  CONTEXT_LOST_MESSAGE,
  TOO_MANY_MESSAGE,
  WEBGL2_MESSAGE,
} from "./BrainCanvas";

beforeEach(() => {
  gl.ok = false;
  gl.built = 0;
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const pending = () => new Promise<never>(() => {});

function provider() {
  return {
    getBrainLayout: vi.fn(pending),
    getNeuronColours: vi.fn(pending),
  } as unknown as TraceProvider & {
    getNeuronColours: ReturnType<typeof vi.fn>;
  };
}

const props = (
  over: Partial<{
    active: boolean;
    position: number;
    summary: TraceSummary;
    provider: TraceProvider;
    onUnavailable: () => void;
  }> = {},
) => ({
  provider: over.provider ?? provider(),
  summary: over.summary ?? fakeSummary(),
  kind: "mlp.intermediate",
  active: over.active ?? true,
  position: over.position ?? 3,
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
  onUnavailable: over.onUnavailable ?? vi.fn(),
});

describe("BrainCanvas", () => {
  it("builds nothing while hidden", () => {
    const onUnavailable = vi.fn();
    render(<BrainCanvas {...props({ active: false, onUnavailable })} />);
    expect(onUnavailable).not.toHaveBeenCalled();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("without WebGL2, says so and asks for another view", () => {
    const onUnavailable = vi.fn();
    const r = render(
      <BrainCanvas {...props({ active: false, onUnavailable })} />,
    );
    r.rerender(<BrainCanvas {...props({ active: true, onUnavailable })} />);
    expect(screen.getByRole("alert").textContent).toBe(WEBGL2_MESSAGE);
    expect(WEBGL2_MESSAGE).toBe("Brain view needs WebGL2.");
    expect(onUnavailable).toHaveBeenCalledTimes(1);
  });

  it("requests no colours while hidden, and the current ones on showing", () => {
    gl.ok = true;
    const pr = provider();
    const base = { provider: pr, summary: fakeSummary() };
    const r = render(<BrainCanvas {...props({ ...base, position: 3 })} />);
    const asked = () =>
      pr.getNeuronColours.mock.calls.map(
        (c) => (c[0] as { position: number }).position,
      );
    expect(asked()).toEqual([3]);
    r.rerender(
      <BrainCanvas {...props({ ...base, active: false, position: 3 })} />,
    );
    r.rerender(
      <BrainCanvas {...props({ ...base, active: false, position: 5 })} />,
    );
    r.rerender(
      <BrainCanvas {...props({ ...base, active: false, position: 6 })} />,
    );
    expect(asked()).toEqual([3]);
    r.rerender(<BrainCanvas {...props({ ...base, position: 6 })} />);
    expect(asked()).toEqual([3, 6]);
  });

  it("refuses a model with too many neurons and falls back", () => {
    gl.ok = true;
    const s = fakeSummary();
    const huge = {
      ...s,
      model: {
        components: s.model.components.map((c) => ({
          ...c,
          width: 3_000_000,
        })),
      },
    };
    const onUnavailable = vi.fn();
    const pr = provider();
    render(
      <BrainCanvas
        {...props({ summary: huge, provider: pr, onUnavailable })}
      />,
    );
    expect(screen.getByRole("alert").textContent).toBe(TOO_MANY_MESSAGE);
    expect(TOO_MANY_MESSAGE).toBe("Too many neurons for the Brain view.");
    expect(onUnavailable).toHaveBeenCalledTimes(1);
    expect(pr.getNeuronColours).not.toHaveBeenCalled();
  });

  it("context lost while hidden: no view switch; click reloads", () => {
    gl.ok = true;
    const onUnavailable = vi.fn();
    const base = {
      summary: fakeSummary(),
      provider: provider(),
      onUnavailable,
    };
    const r = render(<BrainCanvas {...props(base)} />);
    r.rerender(<BrainCanvas {...props({ ...base, active: false })} />);
    const canvas = screen.getByLabelText("Brain view");
    act(() => {
      canvas.dispatchEvent(new Event("webglcontextlost"));
    });
    expect(onUnavailable).not.toHaveBeenCalled();
    const btn = screen.getByRole("button", { name: CONTEXT_LOST_MESSAGE });
    expect(CONTEXT_LOST_MESSAGE).toBe(
      "Brain view lost its graphics context. Click to reload.",
    );
    expect(gl.built).toBe(1);
    r.rerender(<BrainCanvas {...props(base)} />);
    fireEvent.click(btn);
    expect(gl.built).toBe(2);
    expect(
      screen.queryByRole("button", { name: CONTEXT_LOST_MESSAGE }),
    ).toBeNull();
  });

  it("context lost while shown: falls back to another view", () => {
    gl.ok = true;
    const onUnavailable = vi.fn();
    render(<BrainCanvas {...props({ onUnavailable })} />);
    act(() => {
      screen
        .getByLabelText("Brain view")
        .dispatchEvent(new Event("webglcontextlost"));
    });
    expect(onUnavailable).toHaveBeenCalledTimes(1);
  });
});
