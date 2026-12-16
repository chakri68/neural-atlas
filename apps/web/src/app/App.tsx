import { lazy, Suspense, useEffect, useState } from "react";

// Dev-only atlas harness; the DEV constant drops it (and its chunk) from production builds.
const AtlasDev = import.meta.env.DEV
  ? lazy(() => import("../dev/AtlasDev"))
  : null;

export type Route =
  | { name: "landing" }
  | { name: "view" }
  | { name: "docs"; page: string | null };

export function parseHash(hash: string): Route {
  const path = hash.replace(/^#\/?/, "");
  const [head, ...rest] = path.split("/");
  if (head === "view") return { name: "view" };
  if (head === "docs") return { name: "docs", page: rest[0] || null };
  return { name: "landing" };
}

function Landing() {
  return (
    <main className="page">
      <h1 className="title">Neural Atlas</h1>
      <section>
        <h2>Explore a recording</h2>
      </section>
      <section>
        <h2>Run your own model</h2>
      </section>
    </main>
  );
}

function Workspace() {
  return (
    <main className="page">
      <h2>Workspace</h2>
    </main>
  );
}

function Docs({ page }: { page: string | null }) {
  return (
    <main className="page">
      <h2>Docs</h2>
      {page ? <p>{page}</p> : null}
    </main>
  );
}

export function App() {
  const [hash, setHash] = useState(() => window.location.hash);
  useEffect(() => {
    const on = () => setHash(window.location.hash);
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  if (AtlasDev && hash.startsWith("#/dev/atlas"))
    return (
      <Suspense fallback={null}>
        <AtlasDev />
      </Suspense>
    );
  const route = parseHash(hash);
  switch (route.name) {
    case "view":
      return <Workspace />;
    case "docs":
      return <Docs page={route.page} />;
    default:
      return <Landing />;
  }
}
