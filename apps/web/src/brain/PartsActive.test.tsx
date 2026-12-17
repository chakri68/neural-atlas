import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { TraceProvider } from "../trace/provider";
import { PartsActive } from "./PartsActive";
import { testMap } from "./testMap";

afterEach(cleanup);

const map = testMap({ widths: [8], k: 2, partOf: (i) => (i < 4 ? 0 : 1) });

function setup() {
  const calls: {
    position: number;
    resolve: (a: Float32Array) => void;
    reject: (e: unknown) => void;
  }[] = [];
  const provider = {
    getPartActivity: vi.fn(
      (req: { position: number }) =>
        new Promise<Float32Array>((resolve, reject) =>
          calls.push({ position: req.position, resolve, reject }),
        ),
    ),
  } as unknown as TraceProvider;
  const el = (position: number) => (
    <PartsActive
      provider={provider}
      map={map}
      kind="mlp.intermediate"
      position={position}
      transform="symlog"
      pinned={null}
      onPick={() => {}}
    />
  );
  return { calls, el };
}

const entries = () =>
  Array.from(
    screen
      .getByRole("list", { name: "Parts active now" })
      .querySelectorAll("button"),
  );

describe("PartsActive", () => {
  it("bars show absolute activity on the 0–1 scale, not relative to the top", async () => {
    const { calls, el } = setup();
    render(el(3));
    await act(async () =>
      calls[0]!.resolve(new Float32Array([0.3, 0.15, NaN])),
    );
    const widths = entries().map(
      (b) =>
        (b.querySelector(".brain-parts-bar > span") as HTMLElement).style.width,
    );
    expect(widths).toEqual(["30%", "15%"]);
  });

  it("hides results for an earlier token as soon as the token changes", async () => {
    const { calls, el } = setup();
    const r = render(el(3));
    await act(async () =>
      calls[0]!.resolve(new Float32Array([0.3, 0.15, NaN])),
    );
    expect(entries()).toHaveLength(2);
    r.rerender(el(4));
    expect(entries()).toHaveLength(0);
    await act(async () => calls[1]!.resolve(new Float32Array([0.1, 0.5, NaN])));
    expect(entries().map((b) => b.dataset.part)).toEqual(["1", "0"]);
  });

  it("a failed request clears the panel", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const { calls, el } = setup();
    const r = render(el(3));
    await act(async () =>
      calls[0]!.resolve(new Float32Array([0.3, 0.15, NaN])),
    );
    r.rerender(el(4));
    await act(async () => calls[1]!.reject(new Error("boom")));
    expect(entries()).toHaveLength(0);
    expect(screen.getByText("Not available at this token.")).toBeTruthy();
  });
});
