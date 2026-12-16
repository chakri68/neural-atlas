import { describe, expect, it } from "vitest";
import golden from "../../../../examples/fixtures/colour-golden.json";
import {
  NONFINITE_RGB,
  buildLut,
  colourise,
  legendText,
  overviewRowScale,
  toUnit,
  type Transform,
} from "./colour";

const lum = (lut: Uint8Array, i: number) =>
  0.2126 * lut[i * 4]! + 0.7152 * lut[i * 4 + 1]! + 0.0722 * lut[i * 4 + 2]!;

describe("toUnit golden", () => {
  for (const c of golden.cases) {
    for (const t of ["linear", "symlog", "percentile"] as Transform[]) {
      it(`${c.name} ${t} matches Python to_unit`, () => {
        const exp = c.expected[t];
        c.values.forEach((v, i) => {
          expect(Math.abs(toUnit(v, t, c.pct) - exp[i]!)).toBeLessThan(1e-6);
        });
      });
    }
  }
});

describe("buildLut", () => {
  it("sequential endpoints", () => {
    const s = buildLut("sequential");
    expect(s.length).toBe(256 * 4);
    expect([...s.slice(0, 4)]).toEqual([0, 0, 0, 255]);
    expect([...s.slice(255 * 4, 256 * 4)]).toEqual([255, 231, 170, 255]);
  });
  it("diverging layout", () => {
    const d = buildLut("diverging");
    expect(d.length).toBe(512 * 4);
    expect([...d.slice(0, 4)]).toEqual([236, 231, 218, 255]);
    expect([...d.slice(255 * 4, 255 * 4 + 4)]).toEqual([0, 0, 0, 255]);
    expect([...d.slice(256 * 4, 256 * 4 + 4)]).toEqual([0, 0, 0, 255]);
    expect([...d.slice(511 * 4, 512 * 4)]).toEqual([255, 231, 170, 255]);
  });
  it("luminance is non-decreasing along each half", () => {
    const s = buildLut("sequential");
    for (let i = 1; i < 256; i++)
      expect(lum(s, i)).toBeGreaterThanOrEqual(lum(s, i - 1));
    const d = buildLut("diverging");
    for (let i = 1; i < 256; i++)
      expect(lum(d, i)).toBeLessThanOrEqual(lum(d, i - 1));
    for (let i = 257; i < 512; i++)
      expect(lum(d, i)).toBeGreaterThanOrEqual(lum(d, i - 1));
  });
});

describe("colourise", () => {
  const pct = [0, 0, 0, 1, 1, 1, 1, 1, 1];
  const run = (
    v: number[],
    opts: Partial<Parameters<typeof colourise>[2]> = {},
  ) => {
    const out = new Uint8ClampedArray(v.length * 4);
    colourise(new Float32Array(v), out, {
      transform: "linear",
      palette: "sequential",
      pct,
      ...opts,
    });
    return out;
  };
  it("maps zero to black and top to the ramp end", () => {
    expect([...run([0, 1])]).toEqual([0, 0, 0, 255, 255, 231, 170, 255]);
  });
  it("non-finite is solid warn colour", () => {
    const o = run([NaN, Infinity, -Infinity]);
    for (let i = 0; i < 3; i++)
      expect([...o.slice(i * 4, i * 4 + 4)]).toEqual([...NONFINITE_RGB, 255]);
  });
  it("empty mask gives transparent, even over data", () => {
    const o = run([1, 1], { empty: Uint8Array.of(0, 1) });
    expect([...o.slice(0, 4)]).toEqual([255, 231, 170, 255]);
    expect([...o.slice(4, 8)]).toEqual([0, 0, 0, 0]);
  });
  it("empty wins over non-finite", () => {
    expect([...run([NaN], { empty: Uint8Array.of(1) })]).toEqual([0, 0, 0, 0]);
  });
  it("dim multiplies alpha", () => {
    const o = run([1, NaN], { dim: 0.35 });
    expect(o[3]).toBe(Math.round(255 * 0.35));
    expect(o[7]).toBe(Math.round(255 * 0.35));
  });
  it("diverging picks half by sign", () => {
    const o = run([1, -1], { palette: "diverging" });
    expect([...o.slice(0, 4)]).toEqual([255, 231, 170, 255]);
    expect([...o.slice(4, 8)]).toEqual([236, 231, 218, 255]);
  });
});

describe("overviewRowScale", () => {
  it("uses median and max over content, skipping null and non-content", () => {
    const r = overviewRowScale(
      [1, 2, null, 100, 3, 4],
      [true, true, true, false, true, true],
    );
    expect(r.c).toBe(2.5);
    expect(r.top).toBe(4);
  });
  it("empty gives zeros", () => {
    expect(overviewRowScale([null], [true])).toEqual({ c: 0, top: 0 });
  });
});

describe("legendText", () => {
  const pct = [0, 0, 0, 0.0123456, 0, 0, 2.5, 9.87654, 20];
  it("symlog", () => {
    expect(legendText("symlog", pct, false)).toBe(
      "Scale: per layer · symlog c = p50 0.0123, top = p99.9 9.88",
    );
  });
  it("linear", () => {
    expect(legendText("linear", pct, false)).toBe(
      "Scale: per layer · linear top = p99 2.5",
    );
  });
  it("symlog top falls back to max when p99.9 <= 0", () => {
    expect(legendText("symlog", [0, 0, 0, 0.5, 0, 0, 0, 0, 5], false)).toBe(
      "Scale: per layer · symlog c = p50 0.5, top = p99.9 5",
    );
  });
  it("drops trailing zeros (controller ruling: 0.0300 prints as 0.03)", () => {
    expect(legendText("linear", [0, 0, 0, 0, 0, 0, 0.03, 0, 1], false)).toBe(
      "Scale: per layer · linear top = p99 0.03",
    );
  });
  it("percentile and shared", () => {
    expect(legendText("percentile", pct, false)).toBe(
      "Scale: per layer · percentile rank",
    );
    expect(legendText("percentile", pct, true)).toBe(
      "Scale: shared · percentile rank",
    );
  });
});
