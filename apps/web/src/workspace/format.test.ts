import { describe, expect, it } from "vitest";
import { formatStored, formatValue, roundFloat16 } from "./format";

describe("formatStored", () => {
  it("prints the shortest decimal that round-trips the float16 value", () => {
    expect(formatStored(0.028778076171875, "float16")).toBe("+0.02878");
    expect(formatStored(2.48046875, "float16")).toBe("+2.48");
    expect(formatStored(-0.5, "float16")).toBe("−0.5");
    expect(formatStored(1024, "float16")).toBe("+1024");
    expect(formatStored(0, "float16")).toBe("+0");
    expect(formatStored(-0, "float16")).toBe("−0");
  });

  it("round-trips every checked float16 value", () => {
    for (const v of [1e-7, 6.1035e-5, 0.1, 3.14159, 100.3, 65504]) {
      const h = roundFloat16(v);
      const s = formatStored(h, "float16").replace("−", "-").replace("+", "");
      expect(roundFloat16(Number(s))).toBe(h);
    }
  });

  it("uses up to 9 significant figures for float32", () => {
    expect(formatStored(Math.fround(0.1), "float32")).toBe("+0.1");
    expect(formatStored(Math.fround(1 / 3), "float32")).toBe("+0.33333334");
    expect(formatStored(Math.fround(-123456.789), "float32")).toBe(
      "−123456.79",
    );
  });

  it("keeps the 4 figure hover format separate", () => {
    expect(formatValue(0.028778)).toBe("+0.02878");
    expect(formatValue(2.48046875)).toBe("+2.480");
  });
});
