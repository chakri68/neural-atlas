import { useEffect } from "react";
import type { WorkspaceStore } from "./store";
import { hasWebGL2 } from "./webgl";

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

/** Space belongs to a focused button or link (it activates it). */
const onControl = (t: EventTarget | null): boolean =>
  (t as HTMLElement | null)?.closest?.("button, a, [role=button]") != null;

/** Handle a workspace shortcut. Returns true when the key was consumed. */
export function handleKey(e: KeyboardEvent, store: WorkspaceStore): boolean {
  if (e.ctrlKey || e.metaKey || e.altKey || isTyping(e.target)) return false;
  const s = store.getState();
  switch (e.key) {
    case " ":
      if (onControl(e.target)) return false;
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
    case "1":
      if (!hasWebGL2()) return false;
      s.setView("brain");
      return true;
    case "2":
      s.setView("overview");
      return true;
    case "3":
      s.setView("units");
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
    // Space is consumed on keydown, so keep keyup from re-triggering page behaviour.
    const up = (e: KeyboardEvent) => {
      if (e.key === " " && !isTyping(e.target) && !onControl(e.target))
        e.preventDefault();
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, [store]);
}
