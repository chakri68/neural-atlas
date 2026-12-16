/**
 * Dev-only harness (#/dev/atlas): opens a fixture and renders the real workspace until the
 * opening flow (Task 7) exists. Never part of a production build: App imports it only in DEV.
 */
import { useEffect, useState } from "react";
import { ArchiveTraceProvider, type TraceSummary } from "../trace/provider";
import { Workspace } from "../workspace/Workspace";

export default function AtlasDev() {
  const [opened, setOpened] = useState<{
    provider: ArchiveTraceProvider;
    summary: TraceSummary;
    source: { blob: Blob; name: string };
  } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const file =
      new URLSearchParams(window.location.hash.split("?")[1] ?? "").get(
        "file",
      ) ?? "tiny-valid.natlas";
    const provider = new ArchiveTraceProvider();
    let live = true;
    fetch(`/__dev/fixtures/${file}`)
      .then((r) => r.blob())
      .then(async (blob) => {
        const summary = await provider.open(blob, file);
        if (live)
          setOpened({ provider, summary, source: { blob, name: file } });
      })
      .catch((e: unknown) => live && setError(String(e)));
    return () => {
      live = false;
      provider.close();
    };
  }, []);

  if (error) return <pre className="page">{error}</pre>;
  if (!opened) return <p className="page">Opening…</p>;
  return (
    <Workspace
      provider={opened.provider}
      summary={opened.summary}
      source={opened.source}
      onError={(e) => setError(String(e))}
    />
  );
}
