import { beforeEach, describe, expect, it, vi } from "vitest";
import type {
  BrainLayout,
  BrainLayoutRequest,
  NeuronColours,
  NeuronColoursRequest,
  TraceProvider,
  TraceSummary,
} from "../trace/provider";
import { fakeSummary } from "../workspace/testing";
import {
  BrainController,
  clearBrainLayoutCache,
  type ColourParams,
} from "./controller";
import { partsLayout } from "./partsLayout";
import type { BrainRendererLike } from "./renderer";
import { testMap } from "./testMap";

const KIND = "mlp.intermediate";
const OTHER = "mlp.other";

/** Two kinds: mlp.intermediate (2 layers × 48) and mlp.other (2 layers × 8). */
function summary(): TraceSummary {
  const s = fakeSummary();
  const base = s.stats.kinds[KIND]!;
  return {
    ...s,
    model: {
      components: [
        ...s.model.components,
        ...[0, 1].map((layer) => ({
          ...s.model.components[0]!,
          kind: OTHER,
          layer,
          width: 8,
        })),
      ],
    },
    stats: { ...s.stats, kinds: { ...s.stats.kinds, [OTHER]: base } },
    coverage: { ...s.coverage, kinds: [KIND, OTHER] },
  };
}

interface Deferred<T> {
  resolve(v: T): void;
  reject(e: unknown): void;
}

interface Call<Req, Res> extends Deferred<Res> {
  req: Req;
  signal?: AbortSignal;
}

function fakeProvider() {
  const layouts: Call<BrainLayoutRequest, BrainLayout>[] = [];
  const colours: Call<NeuronColoursRequest, NeuronColours>[] = [];
  const provider = {
    getBrainLayout: vi.fn(
      (req: BrainLayoutRequest, signal?: AbortSignal) =>
        new Promise<BrainLayout>((resolve, reject) =>
          layouts.push({ req, signal, resolve, reject }),
        ),
    ),
    getNeuronColours: vi.fn(
      (req: NeuronColoursRequest, signal?: AbortSignal) =>
        new Promise<NeuronColours>((resolve, reject) =>
          colours.push({ req, signal, resolve, reject }),
        ),
    ),
  } as unknown as TraceProvider;
  return { provider, layouts, colours };
}

function fakeRenderer() {
  const calls: { op: string; args: unknown[] }[] = [];
  const r: BrainRendererLike = {
    setPositions: (...args) => calls.push({ op: "setPositions", args }),
    setColours: (...args) => calls.push({ op: "setColours", args }),
    setGrey: (...args) => calls.push({ op: "setGrey", args }),
    setHighlight: (...args) => calls.push({ op: "setHighlight", args }),
    setGroups: (...args) => calls.push({ op: "setGroups", args }),
    setBand: (...args) => calls.push({ op: "setBand", args }),
    render: () => false,
    resize: () => {},
    destroy: () => calls.push({ op: "destroy", args: [] }),
  };
  return { r, calls };
}

const flush = () => new Promise((r) => setTimeout(r, 0));

const layoutOf = (layer: number, width: number): BrainLayout => ({
  layer,
  width,
  xy: new Float32Array(width * 2).fill(0.25),
});

/** Every byte of a layer's colours is the position, so the test can tell positions apart. */
const coloursAt = (
  position: number,
  widths: number[],
  recorded: boolean[] = widths.map(() => true),
): NeuronColours => ({
  position,
  layers: widths.map((width, i) => ({
    recorded: recorded[i]!,
    width,
    rgba: new Uint8ClampedArray(width * 4).fill(recorded[i] ? position : 0),
  })),
});

const params = (position: number): ColourParams => ({
  position,
  transform: "symlog",
  palette: "sequential",
  scaleMode: "layer",
  dimTemplates: false,
});

function setup() {
  const p = fakeProvider();
  const rr = fakeRenderer();
  const c = new BrainController(p.provider, summary(), rr.r, {
    now: () => 0,
    reducedMotion: () => true,
  });
  return { ...p, ...rr, c };
}

beforeEach(() => clearBrainLayoutCache());

describe("BrainController layout", () => {
  it("requests layers one at a time, in order, and reports progress", async () => {
    const { c, layouts, calls } = setup();
    c.setKind(KIND);
    // Placeholder positions go up at once.
    expect(calls.filter((x) => x.op === "setPositions")).toHaveLength(1);
    expect((calls[0]!.args[0] as Float32Array).length).toBe(96 * 3);
    await flush();
    expect(layouts.map((x) => x.req)).toEqual([{ kind: KIND, layer: 0 }]);
    expect(c.layoutProgress()).toEqual({ done: 0, total: 2, tooFew: [] });
    layouts[0]!.resolve(layoutOf(0, 48));
    await flush();
    expect(layouts.map((x) => x.req.layer)).toEqual([0, 1]);
    expect(c.layoutProgress().done).toBe(1);
    layouts[1]!.resolve({
      layer: 1,
      width: 48,
      xy: null,
      reason: "too-few-tokens",
    });
    await flush();
    expect(c.layoutProgress()).toEqual({ done: 2, total: 2, tooFew: [1] });
    expect(calls.filter((x) => x.op === "setPositions")).toHaveLength(2);
  });

  it("sets block ids as point groups once per setKind, after positions", async () => {
    const { c, layouts, calls } = setup();
    c.setKind(KIND);
    const ops = calls.map((x) => x.op);
    expect(ops.indexOf("setGroups")).toBeGreaterThan(
      ops.indexOf("setPositions"),
    );
    const g = calls.find((x) => x.op === "setGroups")!.args[0] as Uint16Array;
    expect(g).toBeInstanceOf(Uint16Array);
    expect(Array.from(g)).toEqual([
      ...Array<number>(48).fill(0),
      ...Array<number>(48).fill(1),
    ]);
    await flush();
    layouts[0]!.resolve(layoutOf(0, 48));
    await flush();
    expect(calls.filter((x) => x.op === "setGroups")).toHaveLength(1);
  });

  it("waits for the latest colour request before the next layer", async () => {
    const { c, layouts, colours } = setup();
    c.setKind(KIND);
    await flush();
    expect(layouts.map((x) => x.req.layer)).toEqual([0]);
    c.setColourParams(params(7));
    layouts[0]!.resolve(layoutOf(0, 48));
    await flush();
    expect(layouts).toHaveLength(1);
    colours.at(-1)!.resolve(coloursAt(7, [48, 48]));
    await flush();
    expect(layouts.map((x) => x.req.layer)).toEqual([0, 1]);
  });

  it("setKind mid-layout aborts and restarts from block 0; going back reuses the cache", async () => {
    const { c, layouts, provider } = setup();
    c.setKind(KIND);
    await flush();
    layouts[0]!.resolve(layoutOf(0, 48));
    await flush();
    layouts[1]!.resolve(layoutOf(1, 48));
    await flush();
    expect(c.layoutProgress().done).toBe(2);

    c.setKind(OTHER);
    await flush();
    expect(layouts[2]!.req).toEqual({ kind: OTHER, layer: 0 });
    expect(c.points).toBe(16);
    c.setKind(KIND);
    expect(layouts[2]!.signal?.aborted).toBe(true);
    layouts[2]!.reject(new DOMException("aborted", "AbortError"));
    await flush();
    expect(provider.getBrainLayout).toHaveBeenCalledTimes(3);
    expect(c.layoutProgress()).toEqual({ done: 2, total: 2, tooFew: [] });
    expect(c.points).toBe(96);

    // Switching mid-layout and back resumes where it stopped.
    c.setKind(OTHER);
    await flush();
    expect(layouts[3]!.req).toEqual({ kind: OTHER, layer: 0 });
  });
});

describe("BrainController limits and cache key", () => {
  it("refuses a model with too many neurons: no positions, no requests", async () => {
    const p = fakeProvider();
    const rr = fakeRenderer();
    const s = summary();
    const huge = {
      ...s,
      model: {
        components: s.model.components.map((c) =>
          c.kind === KIND ? { ...c, width: 3_000_000 } : c,
        ),
      },
    };
    const c = new BrainController(p.provider, huge, rr.r, {
      now: () => 0,
      reducedMotion: () => true,
    });
    c.setKind(KIND);
    c.setColourParams(params(3));
    await flush();
    expect(c.tooMany).toBe(true);
    expect(rr.calls.filter((x) => x.op === "setPositions")).toHaveLength(0);
    expect(p.layouts).toHaveLength(0);
    expect(p.colours).toHaveLength(0);
  });

  it("refuses past the renderer's texture limit", () => {
    const p = fakeProvider();
    const rr = fakeRenderer();
    const c = new BrainController(p.provider, summary(), rr.r, {
      now: () => 0,
      reducedMotion: () => true,
      maxPoints: 50,
    });
    c.setKind(KIND);
    expect(c.tooMany).toBe(true);
    c.setKind(OTHER); // 16 points fit
    expect(c.tooMany).toBe(false);
    expect(c.points).toBe(16);
  });

  it("setKind with recolour: false requests no colours (hidden Brain)", async () => {
    const p = fakeProvider();
    const rr = fakeRenderer();
    const c = new BrainController(p.provider, summary(), rr.r, {
      now: () => 0,
      reducedMotion: () => true,
    });
    c.setKind(KIND);
    c.setColourParams(params(3));
    await flush();
    const n = vi.mocked(p.provider.getNeuronColours).mock.calls.length;
    c.setKind(OTHER, { recolour: false });
    await flush();
    expect(vi.mocked(p.provider.getNeuronColours).mock.calls.length).toBe(n);
    c.setKind(KIND, { recolour: false });
    c.setKind(OTHER); // shown again: OTHER's colours are not cached yet
    await flush();
    expect(
      vi.mocked(p.provider.getNeuronColours).mock.calls.length,
    ).toBeGreaterThan(n);
  });

  it("keys the layout cache by content digest, not trace_id alone", async () => {
    const run = async (digest: string) => {
      const p = fakeProvider();
      const rr = fakeRenderer();
      const c = new BrainController(
        p.provider,
        { ...summary(), digest },
        rr.r,
        { now: () => 0, reducedMotion: () => true },
      );
      c.setKind(KIND);
      for (let i = 0; i < 4; i++) {
        await flush();
        for (const x of p.layouts.splice(0))
          x.resolve(layoutOf(x.req.layer, 48));
      }
      return vi.mocked(p.provider.getBrainLayout).mock.calls.length;
    };
    expect(await run("aaa")).toBe(2);
    expect(await run("aaa")).toBe(0);
    expect(await run("bbb")).toBe(2);
  });
});

describe("BrainController colours", () => {
  const coloured = (calls: { op: string; args: unknown[] }[]) =>
    calls
      .filter((x) => x.op === "setColours")
      .map((x) => (x.args[1] as Uint8ClampedArray)[0]);

  it("drops a stale response that lands after the latest", async () => {
    const { c, colours, calls } = setup();
    c.setKind(KIND);
    c.setColourParams(params(3));
    c.setColourParams(params(5));
    expect(colours.map((x) => x.req.position)).toEqual([3, 5]);
    expect(colours[0]!.signal?.aborted).toBe(true);
    colours[1]!.resolve(coloursAt(5, [48, 48]));
    await flush();
    colours[0]!.resolve(coloursAt(3, [48, 48]));
    await flush();
    expect(coloured(calls)).toEqual([5]);
    expect(c.colouredPosition).toBe(5);
  });

  it("serves a revisit from the cache, prefetches position+1, evicts after 8", async () => {
    const { c, colours, calls, provider } = setup();
    c.setKind(KIND);
    const answer = async () => {
      await flush();
      for (const x of colours.splice(0))
        x.resolve(coloursAt(x.req.position, [48, 48]));
      await flush();
    };
    c.setColourParams(params(1));
    await answer();
    // The prefetch of 2 went out after 1 landed, and was answered.
    expect(
      vi.mocked(provider.getNeuronColours).mock.calls.map((x) => x[0].position),
    ).toEqual([1, 2]);
    await answer();
    const before = vi.mocked(provider.getNeuronColours).mock.calls.length;
    c.setColourParams(params(2));
    expect(coloured(calls).at(-1)).toBe(2);
    // Hit on 2 prefetches 3.
    await flush();
    expect(
      vi.mocked(provider.getNeuronColours).mock.calls.slice(before)[0]![0]
        .position,
    ).toBe(3);
    await answer();

    c.setColourParams(params(1));
    const n = vi.mocked(provider.getNeuronColours).mock.calls.length;
    expect(coloured(calls).at(-1)).toBe(1);
    expect(vi.mocked(provider.getNeuronColours).mock.calls.length).toBe(n);

    // Visit 8 far positions (each also prefetches): 1 falls out.
    for (const p of [20, 40, 60, 80, 100, 120, 140, 160]) {
      c.setColourParams(params(p));
      await answer();
      await answer();
    }
    const m = vi.mocked(provider.getNeuronColours).mock.calls.length;
    c.setColourParams(params(1));
    expect(vi.mocked(provider.getNeuronColours).mock.calls.length).toBe(m + 1);
  });

  it("greys unrecorded layers", async () => {
    const { c, colours, calls } = setup();
    c.setKind(KIND);
    c.setColourParams(params(4));
    colours[0]!.resolve(coloursAt(4, [48, 48], [true, false]));
    await flush();
    expect(calls.filter((x) => x.op === "setGrey").map((x) => x.args)).toEqual([
      [48, 48],
    ]);
  });

  it("re-requests on a new transform without re-laying out", async () => {
    const { c, colours, provider } = setup();
    c.setKind(KIND);
    await flush();
    c.setColourParams(params(4));
    c.setColourParams({ ...params(4), transform: "linear" });
    expect(colours.map((x) => x.req.transform)).toEqual(["symlog", "linear"]);
    // Only the initial block-0 layout request; recolouring never re-lays out.
    expect(provider.getBrainLayout).toHaveBeenCalledTimes(1);
  });
});

describe("BrainController during playback", () => {
  it("finishes the layout while slow colours keep being superseded", async () => {
    vi.useFakeTimers();
    try {
      const sum = fakeSummary(Array.from({ length: 60 }, (_, i) => `t${i}`));
      const later = <T>(ms: number, v: () => T, signal?: AbortSignal) =>
        new Promise<T>((resolve, reject) => {
          const id = setTimeout(() => resolve(v()), ms);
          signal?.addEventListener("abort", () => {
            clearTimeout(id);
            reject(new DOMException("aborted", "AbortError"));
          });
        });
      const provider = {
        getBrainLayout: vi.fn((req: BrainLayoutRequest, signal?: AbortSignal) =>
          later(50, () => layoutOf(req.layer, 48), signal),
        ),
        getNeuronColours: vi.fn(
          (req: NeuronColoursRequest, signal?: AbortSignal) =>
            later(300, () => coloursAt(req.position, [48, 48]), signal),
        ),
      } as unknown as TraceProvider;
      const { r } = fakeRenderer();
      const c = new BrainController(provider, sum, r, {
        now: () => Date.now(),
        reducedMotion: () => true,
      });
      c.setKind(KIND);
      // Playback: a new token every 100 ms, faster than colours arrive.
      for (let p = 0; p < 40; p++) {
        c.setColourParams(params(p));
        await vi.advanceTimersByTimeAsync(100);
      }
      expect(c.layoutProgress().done).toBe(2);
      // Steps stop: the final token's colours land.
      await vi.advanceTimersByTimeAsync(1000);
      expect(c.colouredPosition).toBe(39);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("BrainController point order", () => {
  it("groupOf is the point's block, or -1 out of range", () => {
    const { c } = setup();
    c.setKind(KIND);
    expect(c.groupOf(0)).toBe(0);
    expect(c.groupOf(47)).toBe(0);
    expect(c.groupOf(48)).toBe(1);
    expect(c.groupOf(95)).toBe(1);
    expect(c.groupOf(-1)).toBe(-1);
    expect(c.groupOf(96)).toBe(-1);
  });

  it("pointToCell and cellToPoint round-trip across a layer boundary", () => {
    const { c } = setup();
    c.setKind(KIND);
    expect(c.pointToCell(47)).toEqual({ layer: 0, unit: 47 });
    expect(c.pointToCell(48)).toEqual({ layer: 1, unit: 0 });
    expect(c.pointToCell(95)).toEqual({ layer: 1, unit: 47 });
    expect(c.pointToCell(96)).toBeNull();
    expect(c.pointToCell(-1)).toBeNull();
    for (const i of [0, 47, 48, 95]) {
      const cell = c.pointToCell(i)!;
      expect(c.cellToPoint(cell.layer, cell.unit)).toBe(i);
    }
    expect(c.cellToPoint(1, 48)).toBe(-1);
    expect(c.cellToPoint(2, 0)).toBe(-1);
  });

  it("destroy aborts in-flight work", async () => {
    const { c, layouts, colours, calls } = setup();
    c.setKind(KIND);
    await flush();
    c.setColourParams(params(3));
    await flush();
    c.destroy();
    expect(layouts[0]!.signal?.aborted).toBe(true);
    expect(colours[0]!.signal?.aborted).toBe(true);
    colours[0]!.resolve(coloursAt(3, [48, 48]));
    await flush();
    expect(calls.filter((x) => x.op === "setColours")).toHaveLength(0);
  });
});

describe("BrainController with a map", () => {
  const mapA = () =>
    testMap({
      widths: [48, 48],
      k: 3,
      partOf: (i) => i % 3,
      uv: (i) => [((i * 37) % 97) / 97 - 0.5, ((i * 53) % 89) / 89 - 0.5],
    });
  const mapB = () =>
    testMap({
      widths: [48, 48],
      k: 4,
      partOf: (i) => (i < 60 ? 0 : i < 80 ? 1 : i < 90 ? 2 : 3),
      uv: (i) => [((i * 11) % 31) / 31 - 0.5, 0.1],
    });
  const positionsSet = (calls: { op: string; args: unknown[] }[]) =>
    calls
      .filter((x) => x.op === "setPositions")
      .map((x) => x.args[0] as Float32Array);
  const groupsSet = (calls: { op: string; args: unknown[] }[]) =>
    calls
      .filter((x) => x.op === "setGroups")
      .map((x) => Array.from(x.args[0] as Uint16Array));
  const blockIds = [...Array<number>(48).fill(0), ...Array<number>(48).fill(1)];

  it("with a matching map, lays out by parts and makes zero getBrainLayout calls", async () => {
    const { c, provider, calls } = setup();
    const m = mapA();
    c.setMap(m);
    c.setKind(KIND);
    await flush();
    await flush();
    expect(provider.getBrainLayout).not.toHaveBeenCalled();
    expect(c.partsApplied).toBe(true);
    const want = partsLayout(m, [48, 48]);
    expect(Array.from(positionsSet(calls).at(-1)!)).toEqual(
      Array.from(want.positions),
    );
    expect(groupsSet(calls).at(-1)).toEqual(Array.from(want.groups));
    expect(c.groupOf(4)).toBe(1);
    expect(c.layoutProgress()).toEqual({ done: 2, total: 2, tooFew: [] });
  });

  it("without a map, uses the block layout", async () => {
    const { c, provider } = setup();
    c.setMap(null);
    c.setKind(KIND);
    await flush();
    expect(provider.getBrainLayout).toHaveBeenCalledTimes(1);
    expect(c.partsApplied).toBe(false);
    expect(c.groupOf(50)).toBe(1);
  });

  it("swapping maps updates the positions and groups; clearing returns to blocks", async () => {
    const { c, provider, calls } = setup();
    c.setKind(KIND);
    await flush();
    expect(provider.getBrainLayout).toHaveBeenCalledTimes(1);
    const a = mapA();
    c.setMap(a);
    expect(Array.from(positionsSet(calls).at(-1)!)).toEqual(
      Array.from(partsLayout(a, [48, 48]).positions),
    );
    const b = mapB();
    c.setMap(b);
    const pb = positionsSet(calls).at(-1)!;
    expect(Array.from(pb)).toEqual(
      Array.from(partsLayout(b, [48, 48]).positions),
    );
    expect(groupsSet(calls).at(-1)).toEqual(
      Array.from(partsLayout(b, [48, 48]).groups),
    );
    c.setMap(null);
    expect(c.partsApplied).toBe(false);
    expect(groupsSet(calls).at(-1)).toEqual(blockIds);
    await flush();
    // The block layout resumes where it stopped.
    expect(provider.getBrainLayout).toHaveBeenCalledTimes(2);
  });

  it("a map whose widths do not fit the kind never applies", async () => {
    const { c, provider } = setup();
    c.setMap(mapA());
    c.setKind(OTHER);
    await flush();
    expect(c.partsApplied).toBe(false);
    expect(provider.getBrainLayout).toHaveBeenCalledTimes(1);
  });

  it("block groups on demand: setGroups gets block ids, then part ids again", () => {
    const { c, calls } = setup();
    const m = mapA();
    c.setMap(m);
    c.setKind(KIND);
    c.setGroupMode("blocks");
    expect(groupsSet(calls).at(-1)).toEqual(blockIds);
    expect(c.groupOf(4)).toBe(0);
    c.setGroupMode("parts");
    expect(groupsSet(calls).at(-1)).toEqual(
      Array.from(partsLayout(m, [48, 48]).groups),
    );
    expect(c.groupOf(4)).toBe(1);
  });
});
