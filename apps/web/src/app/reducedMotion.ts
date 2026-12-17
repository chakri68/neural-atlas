/**
 * The reduced-motion query, kept free of React so the Pixi engine (`atlas/`) can use it
 * without pulling in `react-dom`. `motion.ts` re-exports it for UI code.
 */

/** Evaluated on every call so a live OS setting change applies at once. */
export function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}
