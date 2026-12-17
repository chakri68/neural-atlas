import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const eng = vi.hoisted(() => ({
  setActive: vi.fn(),
  setState: vi.fn(),
  command: vi.fn(),
  destroy: vi.fn(),
  create: vi.fn(),
}));
vi.mock("./engine", () => ({
  AtlasEngine: { create: eng.create },
}));

import { AtlasCanvas } from "./AtlasCanvas";
import { fakeProvider, fakeSummary } from "../workspace/testing";

const base = {
  provider: fakeProvider(),
  summary: fakeSummary(),
  view: "overview" as const,
  position: 0,
  transform: "symlog" as const,
  palette: "sequential" as const,
  scaleMode: "layer" as const,
  dimTemplates: true,
  selection: null,
  onHover: () => {},
  onSelect: () => {},
};
const flush = () => new Promise((r) => setTimeout(r, 0));

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("AtlasCanvas active", () => {
  it("creates the engine with the current active flag", async () => {
    eng.create.mockResolvedValue(eng);
    render(<AtlasCanvas {...base} active={false} />);
    await flush();
    expect(eng.create.mock.calls[0]![3]).toBe(false);
  });

  it("activates before applying a camera command in the same commit", async () => {
    eng.create.mockResolvedValue(eng);
    const { rerender } = render(<AtlasCanvas {...base} active={false} />);
    await flush();
    const order: string[] = [];
    eng.setActive.mockImplementation((a: boolean) => order.push(`active:${a}`));
    eng.command.mockImplementation(() => order.push("command"));
    rerender(
      <AtlasCanvas
        {...base}
        active
        cameraCommand={{
          type: "focus",
          target: { layer: 1, unit: 0 },
          nonce: 1,
        }}
      />,
    );
    expect(order).toEqual(["active:true", "command"]);
  });
});
