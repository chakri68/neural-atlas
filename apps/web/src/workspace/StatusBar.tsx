import { formatBytes } from "./format";

export type Verification =
  | { state: "running"; done: number; total: number }
  | { state: "verified" }
  | { state: "failed" };

export function StatusBar({
  verification,
  sizeBytes,
}: {
  verification: Verification;
  sizeBytes: number;
}) {
  return (
    <footer className="statusbar" role="status">
      {verification.state === "running" ? (
        <span>
          {verification.total > 0
            ? `Verifying ${verification.done}/${verification.total}`
            : "Verifying…"}
        </span>
      ) : verification.state === "verified" ? (
        <span className="accent">Verified</span>
      ) : (
        <span className="warn">Verification failed</span>
      )}
      <span className="muted">{formatBytes(sizeBytes)}</span>
    </footer>
  );
}
