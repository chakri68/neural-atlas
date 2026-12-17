# Neural Atlas — backlog

Work that has been agreed but is not yet planned into a milestone. When an item gets a plan, move it there and remove it from here.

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

## Brain view follow-ups

- Highlight a block's sheet on hover, and draw not-yet-arranged points dimmer (design asks for both).
- Colours can lag during fast playback right after opening, while neurons are still being arranged (worker is single-threaded; no colour-over-layout priority).
- Some block labels sit inside the cloud's outline; consider silhouette-only placement.
- Picking uses target positions during the 180 ms ease and while auto-rotating.
- No drag inertia.
- Worker layout path has no point cap of its own (relies on validation and the controller); `componentWidths` allocates per `num_layers` before the cap.
- Software-WebGL default (open in Layers) is only tested with a faked `getContext`.
- Tests: hover-pause and hover-clear are Chromium-checked only; `greyLayers` pins grey data, not painted pixels; "Too few tokens" status only unit-tested; no test that `viewProj` uses `NEAR`.

## Brain shape follow-ups (M8)

- Hovered band: far-side band points lose their depth cue (band forces full alpha).
- Grey (unrecorded) detection is an exact colour match in the shader; fine for current palettes.
- A focused label hidden by the label stride may not blur, leaving its band lit until the next event.
- No timing bound on `buildPositions` (~70 ms for Gemma, measured once).

## Mapping follow-ups (M9)

- Clean up `.stale-N` profile folders left in `.natlas-map-runs`.
- Add an e2e test for a lab-made map auto-loading in the viewer.
- Regions are not crisp where the near and far shell overlap, and only 3-4 part labels fit.
- Grouping stability is loose (Gemma ARI 0.25); try more probes or different features.
- k-means is not cancellable within one k.
