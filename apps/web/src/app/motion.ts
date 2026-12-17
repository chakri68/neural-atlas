import { flushSync } from "react-dom";
import { prefersReducedMotion } from "./reducedMotion";

export { prefersReducedMotion };

interface TransitionLike {
  ready: Promise<unknown>;
  finished: Promise<unknown>;
  updateCallbackDone: Promise<unknown>;
}

type StartViewTransition = (update: () => void) => TransitionLike;

let running = false;

/**
 * Runs a layout-changing state update inside a same-document view transition.
 * The update is always applied immediately when motion is off, the API is
 * missing, or another transition from this helper is still running.
 */
export function withViewTransition(update: () => void): void {
  const start = (
    document as unknown as { startViewTransition?: StartViewTransition }
  ).startViewTransition;
  if (prefersReducedMotion() || typeof start !== "function" || running) {
    update();
    return;
  }
  const transition = start.call(document, () => flushSync(update));
  running = true;
  const swallow = (): void => {};
  transition.ready.catch(swallow);
  transition.updateCallbackDone.catch(swallow);
  transition.finished.then(
    () => {
      running = false;
    },
    () => {
      running = false;
    },
  );
}
