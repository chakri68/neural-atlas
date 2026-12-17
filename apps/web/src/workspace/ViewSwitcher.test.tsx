import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const webgl = vi.hoisted(() => ({ ok: true }));
vi.mock("./webgl", () => ({
  hasWebGL2: () => webgl.ok,
  hasFastWebGL2: () => webgl.ok,
}));

import { ViewSwitcher } from "./ViewSwitcher";

afterEach(cleanup);

describe("ViewSwitcher", () => {
  it("shows three buttons with aria-pressed and reports changes", () => {
    webgl.ok = true;
    const onChange = vi.fn();
    render(<ViewSwitcher view="overview" onChange={onChange} />);
    expect(
      screen
        .getByRole("button", { name: "Layers" })
        .getAttribute("aria-pressed"),
    ).toBe("true");
    expect(
      screen
        .getByRole("button", { name: "Brain" })
        .getAttribute("aria-pressed"),
    ).toBe("false");
    fireEvent.click(screen.getByRole("button", { name: "Neurons" }));
    expect(onChange).toHaveBeenCalledWith("units");
  });

  it("disables Brain without WebGL2", () => {
    webgl.ok = false;
    render(<ViewSwitcher view="overview" onChange={() => {}} />);
    const b = screen.getByRole("button", {
      name: "Brain",
    }) as HTMLButtonElement;
    expect(b.disabled).toBe(true);
    expect(b.title).toBe("Needs WebGL2");
  });
});
