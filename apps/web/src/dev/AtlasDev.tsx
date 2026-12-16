/**
 * Dev-only harness for the atlas canvas (#/dev/atlas). Opens the tiny fixture until the real
 * workspace (Task 7) exists. Never part of a production build: App imports it only in DEV.
 */
import { useEffect, useState } from "react";
import {
  AtlasCanvas,
  type CameraCommand,
  type Cell,
  type HoverCell,
} from "../atlas/AtlasCanvas";
import type { Palette, Transform } from "../atlas/colour";
import { ArchiveTraceProvider, type TraceSummary } from "../trace/provider";

export default function AtlasDev() {
  const [opened, setOpened] = useState<{
    provider: ArchiveTraceProvider;
    summary: TraceSummary;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<"units" | "overview">("units");
  const [position, setPosition] = useState(0);
  const [palette, setPalette] = useState<Palette>("sequential");
  const [transform, setTransform] = useState<Transform>("symlog");
  const [dim, setDim] = useState(true);
  const [selection, setSelection] = useState<Cell | null>(null);
  const [hover, setHover] = useState<HoverCell | null>(null);
  const [cmd, setCmd] = useState<CameraCommand | null>(null);

  useEffect(() => {
    const file =
      new URLSearchParams(window.location.hash.split("?")[1] ?? "").get(
        "file",
      ) ?? "tiny-valid.natlas";
    const provider = new ArchiveTraceProvider();
    let live = true;
    fetch(`/__dev/fixtures/${file}`)
      .then((r) => r.blob())
      .then((b) => provider.open(b, file))
      .then((summary) => {
        if (!live) return;
        const first = summary.tokens.findIndex((t) => t.phase === "generated");
        setPosition(Math.max(0, first));
        setOpened({ provider, summary });
      })
      .catch((e: unknown) => live && setError(String(e)));
    return () => {
      live = false;
      provider.close();
    };
  }, []);

  const n = opened?.summary.tokens.length ?? 1;
  useEffect(() => {
    const camera = (type: CameraCommand["type"]) =>
      setCmd((c) => ({ type, nonce: (c?.nonce ?? 0) + 1 }));
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") setPosition((p) => Math.min(n - 1, p + 1));
      else if (e.key === "ArrowLeft") setPosition((p) => Math.max(0, p - 1));
      else if (e.key === "+" || e.key === "=") camera("zoomIn");
      else if (e.key === "-") camera("zoomOut");
      else if (e.key === "f" || e.key === "F") camera("fit");
      else if (e.key === "o" || e.key === "O")
        setView((v) => (v === "units" ? "overview" : "units"));
      else if (e.key === "Escape") setSelection(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [n]);

  if (error) return <pre className="page">{error}</pre>;
  if (!opened) return <p className="page">Opening…</p>;
  const tok = opened.summary.tokens[position];
  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100vh" }}>
      <div style={{ padding: 8, display: "flex", gap: 12, fontSize: 12 }}>
        <span>
          {view} · token {position}/{n - 1} (
          {tok?.recorded ? tok.phase : "Not recorded"})
        </span>
        <button
          onClick={() => setView(view === "units" ? "overview" : "units")}
        >
          view
        </button>
        <button
          onClick={() =>
            setPalette(palette === "sequential" ? "diverging" : "sequential")
          }
        >
          {palette}
        </button>
        <button
          onClick={() =>
            setTransform(
              transform === "symlog"
                ? "linear"
                : transform === "linear"
                  ? "percentile"
                  : "symlog",
            )
          }
        >
          {transform}
        </button>
        <button onClick={() => setDim(!dim)}>dim {String(dim)}</button>
        <span data-testid="hover">
          hover: {hover ? JSON.stringify(hover) : "none"}
        </span>
        <span>sel: {selection ? JSON.stringify(selection) : "none"}</span>
      </div>
      <div style={{ flex: 1, minHeight: 0 }}>
        <AtlasCanvas
          provider={opened.provider}
          summary={opened.summary}
          view={view}
          position={position}
          transform={transform}
          palette={palette}
          scaleMode="layer"
          dimTemplates={dim}
          selection={selection}
          onHover={setHover}
          onSelect={setSelection}
          onError={(e) => setError(String(e))}
          cameraCommand={cmd}
        />
      </div>
    </div>
  );
}
