import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { Docs } from "../docs/Docs";
import { Landing } from "../landing/Landing";
import { isLabMode } from "../lab/labMode";
import { LabPage } from "../lab/LabPage";
import { DropOverlay, pickFile } from "../landing/OpenFile";
import { Workspace } from "../workspace/Workspace";
import { withViewTransition } from "./motion";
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
  | { name: "lab" }
  | { name: "docs"; page: string | null; anchor: string | null };

export function parseHash(hash: string): Route {
  const path = hash.replace(/^#\/?/, "");
  const [head, ...rest] = path.split("/");
  if (head === "view") return { name: "view" };
  if (head === "lab") return { name: "lab" };
  if (head === "docs")
    return { name: "docs", page: rest[0] || null, anchor: rest[1] || null };
  return { name: "landing" };
}

// One key per opened provider: re-opening the same recording must not keep the old verification state.
const providerKeys = new WeakMap<object, number>();
let nextKey = 0;
const keyOf = (p: object): number => {
  let k = providerKeys.get(p);
  if (k === undefined) providerKeys.set(p, (k = nextKey++));
  return k;
};

function View() {
  const session = useSession();
  useEffect(() => {
    if (session.status === "idle") window.location.replace("#/");
  }, [session.status]);
  switch (session.status) {
    case "open":
      return (
        <Workspace
          key={keyOf(session.provider)}
          provider={session.provider}
          summary={session.summary}
          source={session.source}
          onOpen={pickFile}
          note={session.note}
          fromLab={session.fromLab}
          mapSource={session.mapSource}
          onError={(e) => failSession(e, undefined, session.provider)}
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

export function App() {
  const [hash, setHash] = useState(() => window.location.hash);
  const current = useRef(hash);
  useEffect(() => {
    const on = () => {
      const next = window.location.hash;
      // The session already moved the route synchronously; the browser's own event is a no-op.
      if (next === current.current) return;
      withViewTransition(() => {
        // Read the live hash: a newer hashchange may have landed before this callback runs.
        const live = window.location.hash;
        current.current = live;
        setHash(live);
      });
    };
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

/** The lab exists only when served by `neural-atlas serve`; the hosted build goes back home. */
function Lab() {
  const on = isLabMode();
  useEffect(() => {
    if (!on) window.location.replace("#/");
  }, [on]);
  return on ? <LabPage /> : null;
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
    case "lab":
      return <Lab />;
    case "docs":
      return <Docs page={route.page} anchor={route.anchor} />;
    default:
      return <Landing />;
  }
}
