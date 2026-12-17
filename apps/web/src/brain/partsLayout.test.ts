import { describe, expect, it } from "vitest";
import { patchSquarePointIn, type Patch } from "./geometry";
import { cerebellumBlocks, GROOVE } from "./geometry";
import {
  assignBodies,
  bodyScale,
  partsLayout,
  type PartPatch,
} from "./partsLayout";
import { testMap } from "./testMap";

const L = 10;
const W = 40;
const widths = Array<number>(L).fill(W);
const N = L * W;

/** Six parts of uneven size plus a Quiet part of 20 neurons. */
const SIZES = [120, 80, 60, 50, 40, 30];
function partOfUneven(i: number): number {
  if (i >= N - 20) return 6;
  let acc = 0;
  for (let p = 0; p < SIZES.length; p++) {
    acc += SIZES[p]!;
    if (i < acc) return p;
  }
  return 6;
}
const uvOf = (i: number): [number, number] => {
  const r = Math.sqrt(((i * 0.618034) % 1) * 0.98);
  const th = i * 2.399963;
  return [r * Math.cos(th), r * Math.sin(th)];
};
const unevenMap = () =>
  testMap({ widths, k: 6, partOf: partOfUneven, uv: uvOf });

const rectArea = (r: Patch) => (r.a1 - r.a0) * (r.t1 - r.t0);
const patchArea = (p: PartPatch) =>
  p.rects.reduce((s, r) => s + rectArea(r), 0);

describe("partsLayout", () => {
  it("returns a position per point, part ids as groups, and no NaN", () => {
    const m = unevenMap();
    const out = partsLayout(m, widths);
    expect(out.positions).toHaveLength(N * 3);
    expect(out.groups).toBeInstanceOf(Uint16Array);
    expect(out.groups).toHaveLength(N);
    for (let i = 0; i < N; i++) expect(out.groups[i]).toBe(partOfUneven(i));
    expect(out.positions.every(Number.isFinite)).toBe(true);
    expect(out.anchors).toHaveLength(7);
    for (const a of out.anchors) expect(a!.every(Number.isFinite)).toBe(true);
  });

  it("is deterministic", () => {
    const a = partsLayout(unevenMap(), widths);
    const b = partsLayout(unevenMap(), widths);
    expect(
      Buffer.from(a.positions.buffer).equals(Buffer.from(b.positions.buffer)),
    ).toBe(true);
    expect(a.patches).toEqual(b.patches);
  });

  it("patches on one body are disjoint, with a groove between neighbours", () => {
    const { patches } = partsLayout(unevenMap(), widths);
    const rects = patches.flatMap((p, id) =>
      p ? p.rects.map((r) => ({ id, r })) : [],
    );
    for (const { r } of rects) {
      expect(r.a0).toBeLessThan(r.a1);
      expect(r.t0).toBeLessThan(r.t1);
      expect(r.a0).toBeGreaterThanOrEqual(-1);
      expect(r.a1).toBeLessThanOrEqual(1);
      expect(r.t0).toBeGreaterThanOrEqual(-1);
      expect(r.t1).toBeLessThanOrEqual(1);
    }
    for (let x = 0; x < rects.length; x++)
      for (let y = x + 1; y < rects.length; y++) {
        const p = rects[x]!.r;
        const q = rects[y]!.r;
        if (p.part !== q.part) continue;
        const gap = Math.max(
          q.a0 - p.a1,
          p.a0 - q.a1,
          q.t0 - p.t1,
          p.t0 - q.t1,
        );
        // A groove, not just a touch: at least a sliver of each side's 15%.
        expect(gap).toBeGreaterThan(0.01);
      }
  });

  it("seams between neighbouring patches read as boundaries: at least 3× an M8 groove", () => {
    const { patches } = partsLayout(unevenMap(), widths);
    const C = cerebellumBlocks(L);
    for (const body of ["cerebrum", "cerebellum"] as const) {
      const { sa, st } = bodyScale(body);
      const slot = (2 / (body === "cerebrum" ? L - C : C)) * st;
      const m8 = 2 * GROOVE * slot;
      const rects = patches.flatMap((p) => (p?.part === body ? p.rects : []));
      for (let x = 0; x < rects.length; x++)
        for (let y = x + 1; y < rects.length; y++) {
          const p = rects[x]!;
          const q = rects[y]!;
          const ga = Math.max(q.a0 - p.a1, p.a0 - q.a1) * sa;
          const gt = Math.max(q.t0 - p.t1, p.t0 - q.t1) * st;
          const gap = Math.max(ga, gt);
          // Neighbours only (far-apart patches are trivially separated).
          if (gap < 6 * m8) expect(gap).toBeGreaterThanOrEqual(3 * m8);
        }
    }
  });

  it("patch area is within 15% of proportional to part size, per body", () => {
    const m = unevenMap();
    const { patches } = partsLayout(m, widths);
    for (const body of ["cerebrum", "cerebellum"] as const) {
      const ids = patches.flatMap((p, id) => (p?.part === body ? [id] : []));
      const sizeSum = ids.reduce((s, id) => s + m.parts[id]!.size, 0);
      const areaSum = ids.reduce((s, id) => s + patchArea(patches[id]!), 0);
      for (const id of ids) {
        const want = m.parts[id]!.size / sizeSum;
        const got = patchArea(patches[id]!) / areaSum;
        expect(Math.abs(got / want - 1)).toBeLessThanOrEqual(0.15);
      }
    }
  });

  it("every point lies in its own part's patch (nearest patch sample on its body)", () => {
    const m = unevenMap();
    const { positions, patches } = partsLayout(m, widths);
    // The bodies touch (the cerebellum tucks under the cerebrum), so compare within one body.
    const samples: { id: number; body: string; p: [number, number, number] }[] =
      [];
    // Dense enough that grid spacing is well under the groove.
    const S = 48;
    patches.forEach((pp, id) => {
      if (!pp) return;
      for (const r of pp.rects)
        for (let i = 0; i <= S; i++)
          for (let j = 0; j <= S; j++)
            for (const d of [0, 0.5, 1])
              samples.push({
                id,
                body: pp.part,
                p: patchSquarePointIn(r, -1 + (2 * i) / S, -1 + (2 * j) / S, d),
              });
    });
    let wrong = 0;
    for (let i = 0; i < N; i++) {
      const x = positions[i * 3]!;
      const y = positions[i * 3 + 1]!;
      const z = positions[i * 3 + 2]!;
      let best = Infinity;
      let bestId = -1;
      const body = patches[partOfUneven(i)]!.part;
      for (const s of samples) {
        if (s.body !== body) continue;
        const d = (s.p[0] - x) ** 2 + (s.p[1] - y) ** 2 + (s.p[2] - z) ** 2;
        if (d < best) {
          best = d;
          bestId = s.id;
        }
      }
      if (bestId !== partOfUneven(i)) wrong++;
    }
    expect(wrong).toBe(0);
  });

  it("Quiet takes the underside on both hemispheres; an empty Quiet gets no patch", () => {
    const { patches, anchors } = partsLayout(unevenMap(), widths);
    const q = patches[6]!;
    expect(q.part).toBe("cerebrum");
    expect(q.rects).toHaveLength(2);
    expect(q.rects[0]!.a0).toBe(-1);
    expect(q.rects[1]!.a1).toBe(1);
    expect(anchors[6]).not.toBeNull();

    const noQuiet = testMap({
      widths,
      k: 6,
      partOf: (i) => i % 6,
      uv: uvOf,
    });
    const out = partsLayout(noQuiet, widths);
    expect(out.patches[6]).toBeNull();
    expect(out.anchors[6]).toBeNull();
    expect(out.positions.every(Number.isFinite)).toBe(true);
  });
});

describe("assignBodies", () => {
  const part = (size: number, blocks: number[]) => ({ size, blocks });

  it("sends parts centred in the last 12% of blocks to the cerebellum", () => {
    const late = Array<number>(L).fill(0);
    late[L - 1] = 30;
    const spread = Array<number>(L).fill(10);
    const body = assignBodies(
      [part(100, spread), part(30, late), part(90, spread), part(0, spread)],
      3,
      L,
    );
    expect(body).toEqual(["cerebrum", "cerebellum", "cerebrum", null]);
  });

  it("otherwise gives the cerebellum the smallest parts, about its share", () => {
    const spread = Array<number>(L).fill(10);
    const sizes = [300, 250, 200, 150, 60, 40];
    const body = assignBodies(
      sizes.map((s) => part(s, spread)),
      6,
      L,
    );
    // Total 1000; 12% is 120: the two smallest (40 + 60) fit, the next does not.
    expect(body).toEqual([
      "cerebrum",
      "cerebrum",
      "cerebrum",
      "cerebrum",
      "cerebellum",
      "cerebellum",
    ]);
  });

  it("the cerebellum always takes at least the smallest part, never all of them", () => {
    const spread = Array<number>(L).fill(10);
    expect(assignBodies([part(50, spread), part(50, spread)], 2, L)).toEqual([
      "cerebrum",
      "cerebellum",
    ]);
    expect(assignBodies([part(50, spread)], 1, L)).toEqual(["cerebrum"]);
  });

  it("Quiet always sits on the cerebrum", () => {
    const late = Array<number>(L).fill(0);
    late[L - 1] = 30;
    const spread = Array<number>(L).fill(10);
    expect(
      assignBodies([part(100, spread), part(10, spread), part(30, late)], 2, L),
    ).toEqual(["cerebrum", "cerebellum", "cerebrum"]);
  });
});
