import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { App } from "./App";
import { closeSession, openRecording } from "./session";

afterEach(() => {
  cleanup();
  closeSession();
  window.location.hash = "";
});

describe("App routing", () => {
  it("#/ renders both entry points", () => {
    window.location.hash = "#/";
    render(<App />);
    expect(
      screen.getByRole("heading", { name: "Explore a recording" }),
    ).toBeTruthy();
    expect(
      screen.getByRole("heading", { name: "Run your own model" }),
    ).toBeTruthy();
  });

  it("#/docs renders the first docs page", () => {
    window.location.hash = "#/docs";
    render(<App />);
    expect(
      screen.getByRole("heading", { level: 1, name: "How it works" }),
    ).toBeTruthy();
  });

  it("#/docs/<page>/<anchor> opens that page", () => {
    window.location.hash = "#/docs/reading-the-atlas/colour-scales";
    render(<App />);
    expect(
      screen.getByRole("heading", { level: 1, name: "Reading the atlas" }),
    ).toBeTruthy();
  });

  it("#/view with no recording goes back to the landing page", async () => {
    window.location.hash = "#/view";
    render(<App />);
    await waitFor(() => expect(window.location.hash).toBe("#/"));
  });

  it("opening a non-.natlas file shows the error screen with the exact message", async () => {
    window.location.hash = "#/";
    render(<App />);
    await openRecording({ file: new File(["x"], "notes.txt") });
    expect(
      await screen.findByText(
        "This file isn't a valid Neural Atlas recording.",
      ),
    ).toBeTruthy();
    expect(screen.getByText("Details")).toBeTruthy();
  });
});

describe("theme.css", () => {
  // vitest runs with cwd = apps/web
  const css = readFileSync(resolve(process.cwd(), "src/app/theme.css"), "utf8");
  it("defines the amber tokens", () => {
    expect(css).toMatch(/--accent:\s*#ffb000/i);
    expect(css).toMatch(/--bg:\s*#000000/i);
    expect(css).toMatch(/--warn:\s*#ff6a2b/i);
  });
  it("has a .hatch class", () => {
    expect(css).toMatch(/\.hatch\s*\{/);
  });
});
