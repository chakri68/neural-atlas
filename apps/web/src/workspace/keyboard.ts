import { useEffect } from "react";
import type { WorkspaceStore } from "./store";

const isTyping = (t: EventTarget | null): boolean => {
  const el = t as HTMLElement | null;
  const tag = el?.tagName;
  return (
    tag === "INPUT" ||
    tag === "SELECT" ||
    tag === "TEXTAREA" ||
    el?.isContentEditable === true
  );
};

/** Handle a workspace shortcut. Returns true when the key was consumed. */
export function handleKey(e: KeyboardEvent, store: WorkspaceStore): boolean {
  if (e.ctrlKey || e.metaKey || e.altKey || isTyping(e.target)) return false;
  const s = store.getState();
  switch (e.key) {
    case " ":
      s.togglePlay();
      return true;
    case "ArrowRight":
      s.step(1);
      return true;
    case "ArrowLeft":
      s.step(-1);
      return true;
    case "+":
    case "=":
      s.camCommand("zoomIn");
      return true;
    case "-":
    case "−":
      s.camCommand("zoomOut");
      return true;
    case "f":
    case "F":
      s.camCommand("fit");
      return true;
    case "Escape":
      s.clearSelection();
      return true;
    case "o":
    case "O":
      s.toggleView();
      return true;
    default:
      return false;
  }
}

export function useKeyboard(store: WorkspaceStore): void {
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (handleKey(e, store)) e.preventDefault();
    };
    // A focused button would otherwise also "click" on Space keyup.
    const up = (e: KeyboardEvent) => {
      if (e.key === " " && !isTyping(e.target)) e.preventDefault();
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, [store]);
}
