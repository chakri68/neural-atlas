import { useEffect, useState, type ReactNode } from "react";
import { openRecording } from "../app/session";

/** Opens the system file picker; the chosen file is opened as a recording. */
export function pickFile(): void {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".natlas";
  input.onchange = () => {
    const file = input.files?.[0];
    if (file) void openRecording({ file });
  };
  input.click();
}

export function OpenFileButton({
  className,
  children,
}: {
  className?: string;
  children?: ReactNode;
}) {
  return (
    <button type="button" className={className} onClick={pickFile}>
      {children ?? "Open file…"}
    </button>
  );
}

const hasFiles = (e: DragEvent) =>
  Array.from(e.dataTransfer?.types ?? []).includes("Files");

/** Whole-page drag and drop with an overlay. Non-.natlas files get the "isn't valid" screen. */
export function DropOverlay() {
  const [dragging, setDragging] = useState(false);
  useEffect(() => {
    let depth = 0;
    const enter = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      depth++;
      setDragging(true);
    };
    const over = (e: DragEvent) => {
      if (hasFiles(e)) e.preventDefault();
    };
    const leave = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      depth = Math.max(0, depth - 1);
      if (depth === 0) setDragging(false);
    };
    const drop = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      depth = 0;
      setDragging(false);
      const file = e.dataTransfer?.files[0];
      if (file) void openRecording({ file });
    };
    window.addEventListener("dragenter", enter);
    window.addEventListener("dragover", over);
    window.addEventListener("dragleave", leave);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragenter", enter);
      window.removeEventListener("dragover", over);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("drop", drop);
    };
  }, []);
  if (!dragging) return null;
  return (
    <div className="drop-overlay" role="presentation">
      <div className="drop-box">Drop a .natlas file to open it</div>
    </div>
  );
}
