import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { prefersReducedMotion } from "../app/motion";
import { Docs, Markdown } from "./Docs";
import { PAGES } from "./pages";
import { LegendChip } from "../workspace/LegendChip";
import { fakeSummary } from "../workspace/testing";

vi.mock("../app/motion", () => ({ prefersReducedMotion: vi.fn(() => false) }));

afterEach(cleanup);

describe("Docs", () => {
  it("scrolls to an anchor smoothly unless reduced motion is on", () => {
    const target = document.createElement("div");
    target.id = "anchor-x";
    const scroll = vi.fn();
    target.scrollIntoView = scroll;
    document.body.append(target);
    vi.mocked(prefersReducedMotion).mockReturnValue(false);
    const a = render(<Docs page="recordings" anchor="anchor-x" />);
    expect(scroll).toHaveBeenLastCalledWith({
      block: "start",
      behavior: "smooth",
    });
    a.unmount();
    vi.mocked(prefersReducedMotion).mockReturnValue(true);
    render(<Docs page="recordings" anchor="anchor-x" />);
    expect(scroll).toHaveBeenLastCalledWith({
      block: "start",
      behavior: "auto",
    });
    target.remove();
    vi.mocked(prefersReducedMotion).mockReturnValue(false);
  });

  it("lists the eight pages in order", () => {
    expect(PAGES.map((p) => p.slug)).toEqual([
      "how-it-works",
      "reading-the-atlas",
      "parts-and-mapping",
      "recordings",
      "local-lab",
      "shortcuts",
      "glossary",
      "format",
    ]);
  });

  it.each(PAGES.map((p) => [p.slug, p.title] as const))(
    "%s renders a page heading and a Technical detail section",
    (slug, title) => {
      expect(PAGES.find((p) => p.slug === slug)?.source.length).toBeGreaterThan(
        200,
      );
      render(<Docs page={slug} anchor={null} />);
      expect(
        screen.getByRole("heading", { level: 1, name: title }),
      ).toBeTruthy();
      if (slug !== "shortcuts" && slug !== "glossary")
        expect(
          screen.getAllByRole("heading", { name: /Technical detail/ }).length,
        ).toBeGreaterThan(0);
    },
  );

  it("reading-the-atlas explains symlog", () => {
    render(<Docs page="reading-the-atlas" anchor={null} />);
    expect(screen.getAllByText(/symlog/).length).toBeGreaterThan(0);
  });

  it("defaults to the first page and flags unknown pages", () => {
    const { unmount } = render(<Docs page={null} anchor={null} />);
    expect(
      screen.getByRole("heading", { level: 1, name: PAGES[0]?.title }),
    ).toBeTruthy();
    unmount();
    render(<Docs page="nope" anchor={null} />);
    expect(screen.getByText("No such docs page.")).toBeTruthy();
  });

  it("links prev/next and the page list", () => {
    render(<Docs page="recordings" anchor={null} />);
    const nav = screen.getByRole("navigation", { name: "Docs pages" });
    expect(nav.querySelectorAll("a").length).toBe(PAGES.length);
    expect(
      screen.getByRole("link", { name: /Previous/ }).getAttribute("href"),
    ).toBe("#/docs/parts-and-mapping");
    expect(
      screen.getByRole("link", { name: /Next/ }).getAttribute("href"),
    ).toBe("#/docs/local-lab");
  });

  it("gives headings anchor ids", () => {
    render(<Docs page="reading-the-atlas" anchor={null} />);
    expect(document.getElementById("colour-scales")).toBeTruthy();
    expect(document.getElementById("the-inspector")).toBeTruthy();
  });

  it("keeps raw HTML inert", () => {
    const { container } = render(
      <Markdown
        source={'# Hi\n\n<img src=x onerror="alert(1)">\n\n<b>x</b>'}
      />,
    );
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("b")).toBeNull();
    expect(container.textContent).toContain("<img");
  });

  it("drops markdown images, so docs can never fetch a remote picture", () => {
    const { container } = render(
      <Markdown source={"before ![alt](https://example.com/x.png) after"} />,
    );
    expect(container.querySelector("img")).toBeNull();
  });
});

describe("help links", () => {
  it("the legend chip's ? points at reading-the-atlas", () => {
    render(
      <LegendChip
        summary={fakeSummary()}
        kind="mlp.intermediate"
        layer={0}
        view="units"
        transform="symlog"
        shared={false}
      />,
    );
    const a = screen.getByRole("link", { name: /Help: colour scale/ });
    expect(a.textContent).toBe("?");
    expect(a.getAttribute("href")).toMatch(
      /^#\/docs\/reading-the-atlas(\/colour-scales)?$/,
    );
  });
});
