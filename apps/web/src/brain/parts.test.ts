import { describe, expect, it } from "vitest";
import {
  firesMostOn,
  hoverPartLines,
  inspectorPartLine,
  mapCaption,
  partLabel,
  partOfCell,
  partTooltipLines,
  rankParts,
  topMembers,
} from "./parts";
import { testMap } from "./testMap";

const map = () =>
  testMap({
    widths: [48, 48],
    k: 3,
    probeCount: 444,
    partOf: (i) => (i < 40 ? 0 : i < 70 ? 1 : 2),
    confidence: (i) => (i % 10) / 10,
    parts: {
      0: {
        name: "Dates and times",
        reviewed: true,
        tag_lift: {
          "dates-time": 0.9,
          arithmetic: 0.6,
          code: 0.55,
          french: 0.52,
        },
        top_tokens: ["May", "Friday"],
        top_prompts: [
          { id: "a", prompt: "My flight leaves on the 3rd.", score: 2 },
          { id: "b", prompt: "What day is it?", score: 1.5 },
          { id: "c", prompt: "Noon or midnight?", score: 1.2 },
          { id: "d", prompt: "Not shown", score: 1 },
        ],
      },
      1: {
        auto_name: "tokens: 'Why', 'shine', 'do'",
        tag_lift: { science: 0.49, code: 0.1 },
        top_tokens: ["Why", "shine", "do", "form"],
      },
    },
  });

describe("part copy", () => {
  it("labels use the name, or auto: and the auto name when unreviewed", () => {
    const m = map();
    expect(partLabel(m.parts[0]!)).toBe("Dates and times");
    expect(partLabel(m.parts[1]!)).toBe("auto: tokens: 'Why', 'shine', 'do'");
    expect(partLabel(m.parts[3]!)).toBe("auto: Quiet");
  });

  it("Fires most on: up to 3 tags with lift ≥ 0.5, else top tokens; empty for Quiet", () => {
    const m = map();
    expect(firesMostOn(m, 0)).toEqual([
      "dates and time",
      "numbers and arithmetic",
      "programming code",
    ]);
    expect(firesMostOn(m, 1)).toEqual(["'Why'", "'shine'", "'do'"]);
    expect(firesMostOn(m, 3)).toEqual([]);
  });

  it("the label tooltip lines are exact", () => {
    const m = map();
    expect(partTooltipLines(m, 0)).toEqual([
      "40 neurons",
      "Top blocks: Block 00",
      "“My flight leaves on the 3rd.”",
      "“What day is it?”",
      "“Noon or midnight?”",
      "Fires most on: dates and time, numbers and arithmetic, programming code",
      "From 444 probe prompts",
    ]);
    expect(partTooltipLines(m, 2)).toEqual([
      "26 neurons",
      "Top blocks: Block 01",
      // Nothing to list: the line is left out.
      "From 444 probe prompts",
    ]);
  });

  it("the caption is exact", () => {
    expect(mapCaption(444)).toBe(
      "Illustrative shape. Regions are groups of neurons that fired together on 444 probe prompts; names are guesses from those prompts. Brightness is the value at the selected token.",
    );
  });

  it("hover card and inspector lines are exact", () => {
    const m = map();
    expect(partOfCell(m, 1, 0)).toEqual({ part: 1, confidence: 0.8 });
    expect(hoverPartLines(m, 0, 5)).toEqual([
      "Part: Dates and times",
      "Block 00",
    ]);
    expect(hoverPartLines(m, 1, 30)).toEqual([
      "Part: auto: part 2",
      "Block 01",
    ]);
    expect(inspectorPartLine(m, 0, 8)).toBe(
      "Part: Dates and times (confidence 0.80)",
    );
    expect(partOfCell(m, 2, 0)).toBeNull();
    expect(partOfCell(m, 0, 48)).toBeNull();
  });
});

describe("part ranking and members", () => {
  it("ranks the top parts by activity, skipping parts with no recorded members", () => {
    expect(
      rankParts(new Float32Array([0.2, NaN, 0.9, 0.5, 0.9, 0.1, 0.3]), 5),
    ).toEqual([2, 4, 3, 6, 0]);
  });

  it("lists a part's most confident members, best first, at most 20", () => {
    const m = map();
    const top = topMembers(m, 0, 20);
    expect(top).toHaveLength(20);
    expect(top[0]).toMatchObject({ layer: 0, unit: 9 });
    expect(top[0]!.confidence).toBeCloseTo(0.9, 2);
    expect(top.every((t) => t.unit < 40 && t.layer === 0)).toBe(true);
    for (let i = 1; i < top.length; i++)
      expect(top[i]!.confidence).toBeLessThanOrEqual(top[i - 1]!.confidence);
    expect(topMembers(m, 3, 20)).toEqual([]);
  });
});

describe("tooltip prompts", () => {
  it("are flattened to one line and cut to 90 characters", () => {
    const long = `def f(x):\n    return x\n${"a".repeat(200)}`;
    const m = testMap({
      widths: [4],
      k: 1,
      partOf: () => 0,
      parts: { 0: { top_prompts: [{ id: "a", prompt: long, score: 1 }] } },
    });
    const line = partTooltipLines(m, 0)[2]!;
    expect(line.startsWith("“def f(x): return x aaa")).toBe(true);
    expect(line.endsWith("…”")).toBe(true);
    expect(line.length).toBe(92);
  });
});
