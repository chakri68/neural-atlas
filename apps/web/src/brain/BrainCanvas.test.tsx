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
import type { NatlasMap } from "./mapFile";
import { partsLayout } from "./partsLayout";
import { testMap } from "./testMap";

/** A fake renderer: throws "webgl2" unless `gl.ok`; counts constructions. */
const gl = vi.hoisted(() => ({
  ok: false,
  built: 0,
  calls: [] as { op: string; args: unknown[] }[],
}));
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
    setGroups(...args: unknown[]) {
      gl.calls.push({ op: "setGroups", args });
    }
    setBand(...args: unknown[]) {
      gl.calls.push({ op: "setBand", args });
    }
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
  gl.calls = [];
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
    map: NatlasMap | null;
    showBlock: number | null;
    pinnedPart: number | null;
    onPinPart: (id: number | null) => void;
    onOpenNeuron: () => void;
    transform: "symlog" | "linear";
  }> = {},
) => ({
  map: over.map ?? null,
  showBlock: over.showBlock ?? null,
  pinnedPart: over.pinnedPart ?? null,
  onPinPart: over.onPinPart ?? vi.fn(),
  provider: over.provider ?? provider(),
  summary: over.summary ?? fakeSummary(),
  kind: "mlp.intermediate",
  active: over.active ?? true,
  position: over.position ?? 3,
  transform: over.transform ?? ("symlog" as const),
  palette: "sequential" as const,
  scaleMode: "layer" as const,
  dimTemplates: false,
  selection: null,
  cameraCommand: null,
  onHover: vi.fn(),
  onSelect: vi.fn(),
  onOpenNeuron: over.onOpenNeuron ?? vi.fn(),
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

  describe("band highlight", () => {
    const rect = { left: 0, top: 0, width: 800, height: 600, x: 0, y: 0 };
    let frames: FrameRequestCallback[] = [];
    const flushFrames = () => {
      for (let k = 0; k < 5 && frames.length > 0; k++) {
        const run = frames;
        frames = [];
        act(() => run.forEach((f) => f(performance.now())));
      }
    };
    const bands = () =>
      gl.calls.filter((c) => c.op === "setBand").map((c) => c.args[0]);
    const lastBand = () => bands().at(-1);

    beforeEach(() => {
      gl.ok = true;
      frames = [];
      vi.stubGlobal("requestAnimationFrame", (f: FrameRequestCallback) => {
        frames.push(f);
        return frames.length;
      });
      vi.stubGlobal("cancelAnimationFrame", () => {});
      vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({
        ...rect,
        right: 800,
        bottom: 600,
        toJSON: () => rect,
      } as DOMRect);
    });
    afterEach(() => {
      vi.restoreAllMocks();
    });

    it("sets block ids as groups once per layout", () => {
      const base = { provider: provider(), summary: fakeSummary() };
      const r = render(<BrainCanvas {...props(base)} />);
      const groups = gl.calls.filter((c) => c.op === "setGroups");
      expect(groups).toHaveLength(1);
      const g = groups[0]!.args[0] as Uint16Array;
      expect(g).toBeInstanceOf(Uint16Array);
      expect(Array.from(g)).toEqual([
        ...Array<number>(48).fill(0),
        ...Array<number>(48).fill(1),
      ]);
      r.rerender(<BrainCanvas {...props({ ...base, position: 4 })} />);
      expect(gl.calls.filter((c) => c.op === "setGroups")).toHaveLength(1);
    });

    it("highlights the hovered neuron's block and clears on leave", () => {
      render(<BrainCanvas {...props()} />);
      flushFrames();
      const canvas = screen.getByLabelText("Brain view");
      const pt = window.__naDebug!.brain()!.clientOf(1, 5)!;
      expect(pt).not.toBeNull();
      fireEvent.pointerMove(canvas, { clientX: pt.x, clientY: pt.y });
      flushFrames();
      expect(window.__naDebug!.brain()!.hovered).toBe(48 + 5);
      expect(lastBand()).toBe(1);
      expect(window.__naDebug!.brain()!.band).toBe(1);
      fireEvent.pointerLeave(canvas);
      flushFrames();
      expect(lastBand()).toBeNull();
      expect(window.__naDebug!.brain()!.band).toBeNull();
    });

    it("highlights a block while its label is hovered or focused", () => {
      render(<BrainCanvas {...props()} />);
      const label = screen.getByLabelText("Open Block 01 in Neurons");
      fireEvent.mouseEnter(label);
      expect(lastBand()).toBe(1);
      fireEvent.mouseLeave(label);
      expect(lastBand()).toBeNull();
      fireEvent.focus(label);
      expect(lastBand()).toBe(1);
      fireEvent.blur(label);
      expect(lastBand()).toBeNull();
    });

    it("the most recent of label and neuron hover names the band", () => {
      render(<BrainCanvas {...props()} />);
      flushFrames();
      const canvas = screen.getByLabelText("Brain view");
      const label0 = screen.getByLabelText("Open Block 00 in Neurons");
      // Neuron of block 1 hovered, then label 0 focused: the label wins.
      const pt = window.__naDebug!.brain()!.clientOf(1, 5)!;
      fireEvent.pointerMove(canvas, { clientX: pt.x, clientY: pt.y });
      flushFrames();
      expect(lastBand()).toBe(1);
      fireEvent.focus(label0);
      expect(lastBand()).toBe(0);
      // A new neuron hover wins back.
      const q = window.__naDebug!.brain()!.clientOf(1, 9)!;
      fireEvent.pointerMove(canvas, { clientX: q.x, clientY: q.y });
      flushFrames();
      expect(window.__naDebug!.brain()!.hovered).toBe(48 + 9);
      expect(lastBand()).toBe(1);
      // Blurring the label leaves the neuron's band.
      fireEvent.blur(label0);
      expect(lastBand()).toBe(1);
    });

    it("clears the band on deactivate", () => {
      const base = { provider: provider(), summary: fakeSummary() };
      const r = render(<BrainCanvas {...props(base)} />);
      fireEvent.mouseEnter(screen.getByLabelText("Open Block 00 in Neurons"));
      expect(lastBand()).toBe(0);
      r.rerender(<BrainCanvas {...props({ ...base, active: false })} />);
      expect(lastBand()).toBeNull();
    });
  });

  describe("with a map", () => {
    const rect = { left: 0, top: 0, width: 800, height: 600, x: 0, y: 0 };
    const sum = fakeSummary();
    const partMap = () =>
      testMap({
        widths: [48, 48],
        k: 6,
        probeCount: 444,
        // Parts 0–5 take 16 neurons each; Quiet (6) is empty.
        partOf: (i) => Math.floor(i / 16),
        confidence: (i) => ((i * 7) % 16) / 16,
        parts: {
          0: { name: "Dates", reviewed: true },
          1: { auto_name: "French text" },
        },
      });
    const lastOf = (op: string) =>
      gl.calls.filter((c) => c.op === op).at(-1)?.args[0];
    const blockIds = [
      ...Array<number>(48).fill(0),
      ...Array<number>(48).fill(1),
    ];

    let activity: {
      req: { position: number };
      resolve: (v: Float32Array) => void;
    }[] = [];
    const mapProvider = () => {
      activity = [];
      return {
        getBrainLayout: vi.fn(pending),
        getNeuronColours: vi.fn(pending),
        getPartActivity: vi.fn(
          (req: { position: number }) =>
            new Promise<Float32Array>((resolve) =>
              activity.push({ req, resolve }),
            ),
        ),
      } as unknown as TraceProvider & {
        getBrainLayout: ReturnType<typeof vi.fn>;
        getPartActivity: ReturnType<typeof vi.fn>;
      };
    };

    beforeEach(() => {
      gl.ok = true;
      vi.stubGlobal("requestAnimationFrame", () => 1);
      vi.stubGlobal("cancelAnimationFrame", () => {});
      vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({
        ...rect,
        right: 800,
        bottom: 600,
        toJSON: () => rect,
      } as DOMRect);
    });
    afterEach(() => {
      vi.restoreAllMocks();
    });

    it("lays out by part, makes no layout requests, and labels parts (auto: when unreviewed)", () => {
      const pr = mapProvider();
      const m = partMap();
      render(
        <BrainCanvas {...props({ summary: sum, provider: pr, map: m })} />,
      );
      expect(pr.getBrainLayout).not.toHaveBeenCalled();
      expect(Array.from(lastOf("setGroups") as Uint16Array)).toEqual(
        Array.from(partsLayout(m, [48, 48]).groups),
      );
      expect(screen.getByLabelText("Part: Dates")).toBeTruthy();
      expect(screen.getByLabelText("Part: auto: French text")).toBeTruthy();
      // An empty part has no label; block labels are gone.
      expect(screen.queryByLabelText("Part: auto: Quiet")).toBeNull();
      expect(screen.queryByLabelText("Open Block 00 in Neurons")).toBeNull();
    });

    it("Show block: block ids as groups and that block highlighted; All blocks restores parts", () => {
      const pr = mapProvider();
      const m = partMap();
      const r = render(
        <BrainCanvas {...props({ summary: sum, provider: pr, map: m })} />,
      );
      r.rerender(
        <BrainCanvas
          {...props({ summary: sum, provider: pr, map: m, showBlock: 1 })}
        />,
      );
      expect(Array.from(lastOf("setGroups") as Uint16Array)).toEqual(blockIds);
      expect(lastOf("setBand")).toBe(1);
      r.rerender(
        <BrainCanvas
          {...props({ summary: sum, provider: pr, map: m, showBlock: null })}
        />,
      );
      expect(Array.from(lastOf("setGroups") as Uint16Array)).toEqual(
        Array.from(partsLayout(m, [48, 48]).groups),
      );
      expect(lastOf("setBand")).toBeNull();
    });

    it("hovering a part label highlights it and shows its tooltip", () => {
      render(
        <BrainCanvas {...props({ provider: mapProvider(), map: partMap() })} />,
      );
      const label = screen.getByLabelText("Part: auto: French text");
      fireEvent.mouseEnter(label);
      expect(lastOf("setBand")).toBe(1);
      const tip = screen.getByRole("tooltip");
      expect(tip.textContent).toContain("16 neurons");
      expect(tip.textContent).toContain("From 444 probe prompts");
      fireEvent.mouseLeave(label);
      expect(lastOf("setBand")).toBeNull();
      expect(screen.queryByRole("tooltip")).toBeNull();
    });

    it("clicking a part label lists its 20 most confident neurons; each opens in Neurons", () => {
      const onOpenNeuron = vi.fn();
      // Part 0 has 16 members: all are listed.
      render(
        <BrainCanvas
          {...props({ provider: mapProvider(), map: partMap(), onOpenNeuron })}
        />,
      );
      fireEvent.click(screen.getByLabelText("Part: Dates"));
      const list = screen.getByRole("list", { name: "Most confident neurons" });
      const items = list.querySelectorAll("button");
      expect(items).toHaveLength(16);
      // Confidence (i·7 mod 16)/16 peaks at 15/16 for i = 9.
      expect(items[0]!.textContent).toContain("Block 00 · neuron 9");
      fireEvent.click(items[0]!);
      expect(onOpenNeuron).toHaveBeenCalledWith({ layer: 0, unit: 9 });
    });

    it("Parts active now ranks the top 5 at the current token and drops stale answers", async () => {
      const pr = mapProvider();
      const m = partMap();
      const r = render(
        <BrainCanvas
          {...props({ summary: sum, provider: pr, map: m, position: 3 })}
        />,
      );
      r.rerender(
        <BrainCanvas
          {...props({ summary: sum, provider: pr, map: m, position: 4 })}
        />,
      );
      expect(activity.map((a) => a.req.position)).toEqual([3, 4]);
      // The newer answer lands first, then the stale one: the stale one is ignored.
      await act(async () => {
        activity[1]!.resolve(
          new Float32Array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, NaN]),
        );
      });
      await act(async () => {
        activity[0]!.resolve(
          new Float32Array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3, NaN]),
        );
      });
      const panel = screen.getByRole("list", { name: "Parts active now" });
      const names = Array.from(panel.querySelectorAll("button")).map((b) =>
        b.getAttribute("data-part"),
      );
      expect(names).toEqual(["1", "3", "5", "4", "2"]);
    });

    it("a panel entry asks to pin its part; a pinned part is highlighted and pressed", async () => {
      const pr = mapProvider();
      const m = partMap();
      const onPinPart = vi.fn();
      const base = { summary: sum, provider: pr, map: m, onPinPart };
      const r = render(<BrainCanvas {...props(base)} />);
      await act(async () => {
        activity[0]!.resolve(
          new Float32Array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, NaN]),
        );
      });
      const first = () =>
        screen
          .getByRole("list", { name: "Parts active now" })
          .querySelector("button")!;
      fireEvent.click(first());
      expect(onPinPart).toHaveBeenCalledWith(1);
      r.rerender(<BrainCanvas {...props({ ...base, pinnedPart: 1 })} />);
      expect(lastOf("setBand")).toBe(1);
      expect(first().getAttribute("aria-pressed")).toBe("true");
      // Clicking the pinned entry unpins.
      fireEvent.click(first());
      expect(onPinPart).toHaveBeenLastCalledWith(null);
      // With Show block on, the block is highlighted and no entry is pressed.
      r.rerender(
        <BrainCanvas {...props({ ...base, pinnedPart: 1, showBlock: 0 })} />,
      );
      expect(lastOf("setBand")).toBe(0);
      expect(first().getAttribute("aria-pressed")).toBe("false");
    });

    it("swapping to a map with fewer parts while a part list is open does not crash", () => {
      const pr = mapProvider();
      const big = partMap();
      const small = testMap({
        widths: [48, 48],
        k: 2,
        partOf: (i) => (i < 50 ? 0 : 1),
      });
      const r = render(
        <BrainCanvas {...props({ summary: sum, provider: pr, map: big })} />,
      );
      // Open part 5's list and hover its label.
      const label = screen.getByLabelText("Part: auto: part 5");
      fireEvent.mouseEnter(label);
      fireEvent.click(label);
      expect(
        screen.getByRole("list", { name: "Most confident neurons" }),
      ).toBeTruthy();
      r.rerender(
        <BrainCanvas {...props({ summary: sum, provider: pr, map: small })} />,
      );
      expect(
        screen.queryByRole("list", { name: "Most confident neurons" }),
      ).toBeNull();
      expect(screen.queryByRole("tooltip")).toBeNull();
      expect(screen.getByLabelText("Part: auto: part 1")).toBeTruthy();
      // A stale pinned id from the owner is ignored, not read.
      r.rerender(
        <BrainCanvas
          {...props({ summary: sum, provider: pr, map: small, pinnedPart: 5 })}
        />,
      );
      expect(lastOf("setBand")).toBeNull();
    });

    it("asks for part activity with the map's part per point and part count", () => {
      const pr = mapProvider();
      const m = partMap();
      render(
        <BrainCanvas
          {...props({
            summary: sum,
            provider: pr,
            map: m,
            position: 5,
            transform: "linear",
          })}
        />,
      );
      const req = pr.getPartActivity.mock.calls[0]![0] as {
        kind: string;
        position: number;
        transform: string;
        partOf: Uint8Array;
        parts: number;
      };
      expect(req.kind).toBe("mlp.intermediate");
      expect(req.position).toBe(5);
      expect(req.transform).toBe("linear");
      expect(req.parts).toBe(7);
      expect(req.partOf).toHaveLength(96);
    });

    it("without a map, behaves as blocks (no part activity, block labels)", () => {
      const pr = mapProvider();
      render(<BrainCanvas {...props({ provider: pr })} />);
      expect(pr.getPartActivity).not.toHaveBeenCalled();
      expect(screen.getByLabelText("Open Block 00 in Neurons")).toBeTruthy();
      expect(
        screen.queryByRole("list", { name: "Parts active now" }),
      ).toBeNull();
    });
  });
});
