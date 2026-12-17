import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "../app/App";
import { Landing } from "../landing/Landing";
import { isLabMode, labToken } from "./labMode";

function setMeta(content: string | null) {
  document.head
    .querySelectorAll('meta[name="na-lab"]')
    .forEach((m) => m.remove());
  if (content === null) return;
  const m = document.createElement("meta");
  m.name = "na-lab";
  m.content = content;
  document.head.appendChild(m);
}

afterEach(() => {
  cleanup();
  setMeta(null);
  window.location.hash = "";
  vi.unstubAllGlobals();
});

describe("lab mode", () => {
  it("is on only when the meta tag exists, and its content is the token", () => {
    expect(isLabMode()).toBe(false);
    expect(labToken()).toBeNull();
    setMeta("tok-123");
    expect(isLabMode()).toBe(true);
    expect(labToken()).toBe("tok-123");
  });

  it("hosted: #/lab redirects to the landing page and nothing contacts /api", async () => {
    const spy = vi.fn(() => Promise.reject(new Error("no network")));
    vi.stubGlobal("fetch", spy);
    window.location.hash = "#/lab";
    render(<App />);
    await waitFor(() => expect(window.location.hash).toBe("#/"));
    expect(
      screen.getByRole("heading", { name: "Explore a recording" }),
    ).toBeTruthy();
    const urls = spy.mock.calls.map((c) => String((c as unknown[])[0]));
    expect(urls.filter((u) => u.includes("/api/"))).toEqual([]);
  });

  it("landing card: hosted keeps the docs link", () => {
    render(<Landing />);
    const link = screen.getByRole("link", { name: "Local lab" });
    expect(link.getAttribute("href")).toBe("#/docs/local-lab");
    expect(
      screen.getByText("Needs the free local runtime — see how"),
    ).toBeTruthy();
    expect(screen.queryByText("Coming in the next release")).toBeNull();
  });

  it("landing card: lab mode links to #/lab", () => {
    setMeta("t");
    render(<Landing />);
    const link = screen.getByRole("link", { name: "Open the local lab" });
    expect(link.getAttribute("href")).toBe("#/lab");
  });
});
