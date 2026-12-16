import { lazy, Suspense, useEffect, useState } from "react";
import { Landing } from "../landing/Landing";
import { DropOverlay, pickFile } from "../landing/OpenFile";
import { Workspace } from "../workspace/Workspace";
import { ErrorScreen, LoadingScreen } from "./ErrorScreen";
import {
  cancelOpen,
  closeSession,
  dismissToast,
  failSession,
  useSession,
  useToast,
} from "./session";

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

function View() {
  const session = useSession();
  useEffect(() => {
    if (session.status === "idle") window.location.replace("#/");
  }, [session.status]);
  switch (session.status) {
    case "open":
      return (
        <Workspace
          key={session.summary.manifest.trace_id}
          provider={session.provider}
          summary={session.summary}
          source={session.source}
          onOpen={pickFile}
          note={session.note}
          onError={(e) => failSession(e)}
        />
      );
    case "loading":
      return (
        <LoadingScreen
          name={session.name}
          progress={session.progress}
          onCancel={() => {
            cancelOpen();
            window.location.hash = "#/";
          }}
        />
      );
    case "error":
      return (
        <ErrorScreen
          name={session.name}
          message={session.message}
          details={session.details}
        />
      );
    default:
      return null;
  }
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
  return (
    <>
      <Page route={route} />
      <DropOverlay />
      <Toast />
    </>
  );
}

function Toast() {
  const text = useToast();
  if (!text) return null;
  return (
    <div className="toast" role="status">
      <span>{text}</span>
      <button type="button" aria-label="Dismiss" onClick={dismissToast}>
        ×
      </button>
    </div>
  );
}

function Page({ route }: { route: Route }) {
  // Returning to the landing page closes the recording (terminates its worker).
  useEffect(() => {
    if (route.name === "landing") closeSession();
  }, [route.name]);
  switch (route.name) {
    case "view":
      return <View />;
    case "docs":
      return <Docs page={route.page} />;
    default:
      return <Landing />;
  }
}
