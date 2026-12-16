import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { tokenText } from "./tokenText";

afterEach(cleanup);

describe("tokenText", () => {
  it("substitutes whitespace and control characters", () => {
    expect(tokenText(" India")).toBe("␣India");
    expect(tokenText("a\nb")).toBe("a⏎b");
    expect(tokenText("\t")).toBe("⇥");
    expect(tokenText("\u0007")).toBe("·");
    expect(tokenText("\u0085x")).toBe("·x");
    expect(tokenText("a b")).toBe("a b");
  });

  it("keeps markup as literal text", () => {
    const piece = "<script>alert(1)</script>";
    const { container } = render(<span>{tokenText(piece)}</span>);
    expect(container.querySelector("script")).toBeNull();
    expect(container.textContent).toBe(piece);
  });
});
