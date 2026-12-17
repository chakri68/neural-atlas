# Motion and transitions: design

Status: written 2026-12-17 from the agreed backlog item in `docs/todo.md` ("Motion and transitions"). The user asked for transitions "at least for all the abrupt layout changes" and then asked to start the work; per the standing autonomy preference the design calls below are mine and are listed for review.

## Intent

The viewer jumps when things change: panels appear and vanish, the canvas snaps to a new size, the page swaps whole screens, the atlas pops between views and between tokens. Short motion lets people follow what moved and why, and makes the tool feel finished. Motion is never decoration and never a delay.

## Goals

- Every layout change that today happens in one frame gets a short transition: panels, the notice banner, page flow (landing → loading → workspace / error, docs, lab), the whole-page drop overlay, the hover card and floating chips.
- The atlas canvas: view switch (overview ⇄ neuron grids), token changes, pooled-LOD level swaps, selection outline, minimap jumps.
- The lab: progress steps, estimate panel, streamed tokens.
- Docs: smooth scrolling to anchors and on page change.

## Non-goals

- No new animated features (no ambient motion, idle animation, loading flourishes beyond what exists).
- No change to what any control does, to data, or to the `.natlas` format.

## Anti-goals (would be a failure even if it "works")

- Motion that delays input or the data it reveals. Data is always applied immediately; motion only eases how it appears.
- Motion under `prefers-reduced-motion: reduce`. Every transition becomes instant there (a fade of ≤ 120 ms is allowed for appear/disappear only, never movement).
- Visible lag during playback or fast stepping (held arrow keys, playback at 4×). Rapid changes skip or cut short transitions instead of queueing them.
- A new runtime dependency or a CSP change.
- Flaky e2e: existing specs must stay deterministic.

## Constraints

- Durations: UI 150–250 ms (default 180 ms), camera up to 400 ms (existing `CAMERA_MS` = 250 stays), texture cross-fades ≤ 120 ms.
- One easing family: `cubic-bezier(0.2, 0, 0, 1)` (CSS token) and `easeInOutSine` / ease-out cubic in Pixi.
- Tokens live in `apps/web/src/app/theme.css` as CSS custom properties (`--motion-fast`, `--motion-base`, `--motion-ease`) and are zeroed in a single `@media (prefers-reduced-motion: reduce)` block.
- One JS helper (`app/motion.ts`) exposes `prefersReducedMotion()` (live, via `matchMedia`) and `withViewTransition(update)`; the engine's existing private `reducedMotion()` moves there.
- Browser support: View Transitions where available; elsewhere the change is instant (current behaviour), never broken.

## Approaches considered

1. **Native platform: CSS transitions + same-document View Transitions API + small Pixi tweens (chosen).** No dependency, works with React's conditional rendering (panels are mounted/unmounted today), the View Transition snapshot handles the canvas resize, and unsupported browsers just keep today's instant behaviour. Cost: View Transition snapshots of the WebGL canvas stretch for ~180 ms before the real frame lands; acceptable at this length.
2. **Animation library (e.g. Motion / framer-motion).** Easy layout and exit animations, but ~30–50 KB to the bundle, a second animation model next to Pixi, and exit animations require restructuring every conditional render. Rejected: weight and churn for what CSS now does natively.
3. **Hand-rolled CSS only (keep panels mounted, animate width/grid tracks).** No dependency, but animating track widths resizes the WebGL canvas every frame (renderer resize + re-layout per frame) and needs every unmount turned into a "closing" state. Rejected for layout changes; kept for simple appear/disappear (hover card, overlays, tokens), where it is the right tool.

## Design calls

- **Layout changes** (panel toggle, notice dismiss, route/screen change): wrap the state update in `withViewTransition`, which calls `document.startViewTransition` with `flushSync` when supported and motion is allowed, else runs the update directly. Named transition groups: `stage`, `sidebar-left`, `sidebar-right`, `notice`, `timeline`, `topbar` so pieces slide/resize rather than cross-fade the whole page. Never start a transition while one is running for the same cause (skip, apply directly).
- **Appear/disappear** (hover card, drop overlay, legend chip, privacy note, lab token pieces, lab step state, estimate panel values): CSS only — `@starting-style` + `transition` on opacity/transform for entry; disappearing elements stay instant (no exit animations needed for these).
- **Atlas canvas** (engine): 
  - View switch: rebuild immediately (as now), then fade the tiles container in from 0 over `--motion-base` (no fade-out, so nothing waits).
  - Token change: per sprite, keep the previous texture on a backing sprite and fade the new one in over ≤ 120 ms; if another change lands mid-fade, snap to the latest (no queue). During playback faster than the fade, no cross-fade.
  - LOD level swap: same cross-fade mechanism.
  - Selection outline: tweens to its new rect over 120 ms; hover outline stays instant (it follows the pointer).
  - Minimap click: uses the existing animated `moveCamera` instead of `moveCenter`.
  - Existing camera animation (fit, zoom, focus) is unchanged.
- **Timeline cursor**: CSS `transition: left` only while not dragging/scrubbing and not playing faster than the transition.
- **Docs**: `scroll-behavior: smooth` on the docs scroller, disabled under reduced motion; page change uses the route View Transition.
- **Testing**: Playwright `use.reducedMotion: "reduce"` globally so existing specs are unchanged; one new e2e spec runs with motion on and asserts end states only (panels toggle, view switch, steps) plus "no console errors". Unit tests cover `motion.ts` (reduced motion → direct call; unsupported API → direct call; supported → startViewTransition) and the engine's cross-fade scheduler (snap on interruption, skip during fast playback) as pure logic.

## Left to the builder

Exact group names and CSS keyframes, the cross-fade bookkeeping structure in the engine, which component owns each `withViewTransition` call, and the per-element durations within the constraints above.
