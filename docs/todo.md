# Neural Atlas — backlog

Work that has been agreed but is not yet planned into a milestone. When an item gets a plan, move it there and remove it from here.

## Motion and transitions

Several layout changes in the viewer are currently instant. They should animate, so people can follow what moved and why. Every animation must respect `prefers-reduced-motion: reduce` (switch to an instant change or a short fade). No animation may delay input or the data it reveals. Keep durations short: 150–250 ms for UI, and up to about 400 ms for camera moves.

Abrupt changes to smooth:

- **Camera.** Overview ⇄ neuron grids (the O key), Fit (F), "Go to peak", and +/− zoom should tween the pixi-viewport camera instead of jumping. Pooled-LOD level swaps should cross-fade, not pop.
- **Token stepping and playback.** When a layer's texture changes to the next token, cross-fade it briefly (cancelled by fast stepping). The selection highlight and timeline cursor should slide rather than jump.
- **Workspace chrome.** Collapse/expand of the model navigator and inspector panels. The notice banner appearing and dismissing, with the canvas re-fit eased instead of snapping. The hover card and legend chip appearing.
- **Page flow.** Landing → loading screen → workspace, and the error screen, should fade or slide instead of swapping instantly. The whole-page drop overlay should fade in and out.
- **Lab.** The progress steps advancing, the estimate panel updating, and streamed tokens appearing, with a subtle fade-in per token.
- **Docs.** Page changes and anchor scrolls should use smooth scroll, again respecting reduced motion.

Tests: unit-test the reduced-motion switch, and in e2e emulate `reducedMotion: "reduce"` so existing timing-sensitive specs stay deterministic.

## Launch readiness

- Ship the built web app inside the Python package, so `neural-atlas serve` works after `pip install` or `uvx` without Node or pnpm.
- Choose and add a code licence (an open decision in spec §15).

## Local lab follow-ups

- List the available adapters in `GET /api/v1/capabilities`.
- Add a progress field (done and total tokens) to `GET /api/v1/runs/{id}`, so a reattaching page need not replay the event log.
- Warn before loading a model that may not fit in this computer's memory.
- Add prompt-limit and disk-budget controls to the lab page.
- Show a model's download size before confirming, and let a running download be cancelled.
- Cache registry scans for a few seconds, so a burst of requests does not rescan the model folders each time.
- Serve SSE streams without holding a thread per stream.
- Cap the request body size.
- The cancel e2e test should also assert that no temp folders remain. (Done in the M5 final review fixes.)
