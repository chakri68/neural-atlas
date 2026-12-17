import { useEffect, type ReactNode } from "react";
import Markdown_ from "react-markdown";
import { prefersReducedMotion } from "../app/motion";
import { PAGES } from "./pages";
import "./docs.css";

/** Heading text to anchor id: "Colour scales" -> "colour-scales". */
export function slugify(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

function textOf(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(textOf).join("");
  if (node && typeof node === "object" && "props" in node)
    return textOf((node as { props: { children?: ReactNode } }).props.children);
  return "";
}

function heading(Tag: "h1" | "h2" | "h3") {
  return function Heading({ children }: { children?: ReactNode }) {
    return <Tag id={slugify(textOf(children))}>{children}</Tag>;
  };
}

/** Markdown with no raw HTML: tags in the source stay visible text. */
export function Markdown({ source }: { source: string }) {
  return (
    <Markdown_
      disallowedElements={["img"]}
      components={{ h1: heading("h1"), h2: heading("h2"), h3: heading("h3") }}
    >
      {source}
    </Markdown_>
  );
}

export function Docs({
  page,
  anchor,
}: {
  page: string | null;
  anchor: string | null;
}) {
  const index = page === null ? 0 : PAGES.findIndex((p) => p.slug === page);
  const current = PAGES[index];
  useEffect(() => {
    const target = anchor ? document.getElementById(anchor) : null;
    const behavior = prefersReducedMotion() ? "auto" : "smooth";
    if (target) target.scrollIntoView?.({ block: "start", behavior });
    else window.scrollTo?.({ top: 0, behavior });
  }, [page, anchor]);
  const prev = PAGES[index - 1];
  const next = PAGES[index + 1];
  return (
    <div className="docs">
      <header className="docs-top">
        <a className="brand" href="#/">
          NEURAL ATLAS
        </a>
        <span className="muted">/ docs</span>
        <a className="docs-back" href="#/view">
          Back to atlas →
        </a>
      </header>
      <div className="docs-body">
        <nav aria-label="Docs pages" className="docs-nav">
          {PAGES.map((p) => (
            <a
              key={p.slug}
              href={`#/docs/${p.slug}`}
              aria-current={p.slug === current?.slug ? "page" : undefined}
            >
              {p.title}
            </a>
          ))}
        </nav>
        <main className="docs-main">
          {current ? (
            <>
              <Markdown source={current.source} />
              <div className="docs-pager">
                {prev ? (
                  <a href={`#/docs/${prev.slug}`}>
                    <span className="muted">← Previous</span>
                    <span>{prev.title}</span>
                  </a>
                ) : (
                  <span />
                )}
                {next ? (
                  <a href={`#/docs/${next.slug}`} className="next">
                    <span className="muted">Next →</span>
                    <span>{next.title}</span>
                  </a>
                ) : null}
              </div>
            </>
          ) : (
            <>
              <h1>Docs</h1>
              <p>No such docs page.</p>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
