# M7 Brain View Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Recordings open in a rotatable 3D "brain" point cloud of every MLP neuron. Neurons that behave alike sit together, and the cloud lights up token by token. A plain Brain · Layers · Neurons switcher, with captions and first-visit hints, makes every view self-explanatory.

**Architecture:**
- The trace worker gains two RPCs:
  - per-layer sheet layouts (PCA of activation profiles from raw values);
  - all-layer neuron colours at a position (the same `colourise` path as the unit tiles).
- A dependency-free WebGL2 point renderer draws ~180k points from:
  - a static position buffer;
  - a colour texture that is updated once per step.
- A `BrainCanvas` React component sits beside the Pixi canvas in the stage. It wires the renderer to the existing store (view, position, hover, selection, camera commands).

**Tech Stack:** React 19, Zustand, raw WebGL2, the existing trace Web Worker + RPC, Vitest, Playwright. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-17-brain-view-design.md`. Its "Builder questions settled" section is binding. Project spec: `docs/spec.md`.

## Global Constraints

- **No dependencies or CSP:** no new runtime or dev dependency, and no CSP change.
- **Colour parity:** a neuron's colour at a token is byte-identical in the Brain and Neurons views. Both go through `colourise` with the same `pct` choice as `getUnitTile`: shared scale → `shared_content_percentiles ?? percentiles_content ?? percentiles_all`; otherwise `percentiles_content ?? percentiles_all`.
- **Layout input:**
  - Layouts are computed from raw values over up to **64** evenly sampled recorded content positions.
  - Profile = `log1p(|v| / p50)`, where p50 is the layer's content p50 (`percentiles_content[3] ?? percentiles_all[3]`), z-scored per neuron. A constant profile becomes all zeros.
  - Non-finite values count as 0.
  - The top 2 principal components come from power iteration on the P×P covariance.
  - Coordinates are rank-mapped to fill the unit disc.
  - The output is deterministic for the same input.
- **Too few tokens:** with fewer than 2 recorded content positions, a layer keeps its placeholder layout, and the status shows `Too few tokens to arrange block N`.
- **Point order:** points are ordered layer by layer, then by neuron index. Point *i* reads texel *i* of one RGBA8 colour texture, **2048** texels wide.
- **Unrecorded layers:** a layer that is not recorded at the position is drawn as dim grey `#3a3530` at alpha 0.5, never as zero.
- **Store:**
  - `View = "brain" | "overview" | "units"`, with labels **Brain · Layers · Neurons**.
  - `setView(v)`, wrapped in `withViewTransition` like the other layout changes.
  - Keys **1/2/3** select Brain, Layers and Neurons. **O** toggles Layers ⇄ Neurons, and goes from Brain to Layers.
  - The default view is `"brain"` when WebGL2 is available, else `"overview"`.
- **Motion:**
  - Auto-rotation speed is **0.05 rad/s**, only after **3 s** idle, and never under reduced motion (`prefersReducedMotion()` from `app/reducedMotion.ts`).
  - When a layout lands, points ease into place over **180 ms**. This is instant under reduced motion.
- **Picking:** the nearest projected point within **8 CSS px**, evaluated at most once per animation frame.
- **Colour cache:** the Brain colour cache keeps the last **8** positions, and prefetches position+1 after each step or during playback.
- **Brain caption** (exact copy): `Illustrative shape. Each dot is a neuron; dots close together behaved alike in this recording. Brightness is the value at the selected token. Drag to turn, scroll to zoom.`
- **Layers caption:** `One row per block, one column per token. Brightness summarises each block at each token.`
- **Neurons caption:** `Every neuron in each block at the selected token. Position in the grid is just index order.`
- **Hints:** one dismissible first-visit hint per view, remembered in `localStorage` under `na.hint.<view>`.
- **WebGL2 fallback:** without WebGL2, the Brain switcher option is disabled with the title `Needs WebGL2`.
- **Existing behaviour:** the Layers and Neurons views, the inspector, the hover card, motion and all existing tests keep working. Specs that relied on opening in the overview switch views explicitly.

## Review Focus

1. **Big recordings.** Opening a 26-layer Gemma recording must keep the UI responsive while layouts compute. Layers and Neurons must be usable immediately. Pinned by the worker-abort test (Task 1) and the e2e "switch to Layers during layout" check (Task 5).
2. **Rapid stepping or playback in Brain.** It must end coloured at the final token, with no stale colours from an earlier position landing late. Pinned by the stale-response test (Task 4) and the e2e rapid step (Task 5).
3. **Switching kind or recording mid-layout.** It must not mix layouts or crash. Pinned by the abort/reset test (Task 4).
4. **Recordings with unrecorded layers or positions, or the tiny synthetic fixture with few tokens.** These must show grey or placeholder points, not errors. Pinned by worker tests (Task 1) and e2e on the synthetic fixture (Task 5).
5. **Hover, selection and inspector parity.** Selecting a neuron in Brain, then pressing 3, shows the same neuron selected and focused in Neurons. Pinned by the e2e test (Task 5).

---

### Task 1: Worker data — brain layouts and neuron colours

**Files:**
- Create: `apps/web/src/brain/layoutMath.ts`, `apps/web/src/brain/layoutMath.test.ts`
- Modify: `apps/web/src/trace/protocol.ts`, `apps/web/src/trace/handlers.ts`, `apps/web/src/trace/provider.ts`, and the handler/provider tests (`apps/web/src/trace/*.test.ts`)

**Interfaces:**
- Produces (`layoutMath.ts`, pure):
  - `samplePositions(recordedContent: number[], max = 64): number[]`: evenly spaced, includes the first and last, preserves order.
  - `profiles(data: Float32Array, width: number, positions: number[], p50: number): Float32Array`: `width × P`, z-scored rows.
  - `topTwoComponents(prof: Float32Array, width: number, P: number): Float32Array`: `2 × width` scores, deterministic. Uses a fixed start vector, 50 iterations, and deflation.
  - `rankToDisc(xy: Float32Array): Float32Array`: ranks x and y separately to uniform [-1, 1], then maps the square to the disc with the concentric (Shirley–Chiu) mapping.
- Produces (protocol and provider):
  - `BrainLayoutRequest { kind: string; layer: number }` → `BrainLayout { layer: number; width: number; xy: Float32Array | null; reason?: "too-few-tokens" | "not-recorded" }`
  - `NeuronColoursRequest { kind; position; transform; palette; scaleMode; dimTemplates }` → `NeuronColours { position: number; layers: { recorded: boolean; width: number; rgba: Uint8ClampedArray }[] }`
  - Typed buffers are transferred with `withTransfer`.
  - `TraceProvider.getBrainLayout(req, signal?)` and `TraceProvider.getNeuronColours(req, signal?)`.

- [ ] **Step 1: Write failing tests**
  - `samplePositions`:
    - `([], 64) → []`;
    - 10 positions → all 10;
    - 200 positions → 64 entries, first and last kept, strictly increasing.
  - `profiles`: a constant row gives all zeros; each non-constant row has mean ≈ 0 and std ≈ 1; a non-finite value is treated as 0.
  - `topTwoComponents`:
    - two planted clusters (neurons 0–49 high on positions 0–4, neurons 50–99 high on positions 5–9) separate on component 1, with no overlap of the two groups' ranges;
    - identical input gives identical output, compared with `toEqual`.
  - `rankToDisc`: every output satisfies `x² + y² ≤ 1 + 1e-6`; ties are stable; a single point maps to (0, 0).
  - Handler `getBrainLayout`:
    - synthetic trace → `xy.length === 2 × width`;
    - a layer with fewer than 2 recorded content positions → `xy: null`, `reason: "too-few-tokens"`;
    - a missing layer → `reason: "not-recorded"`;
    - an aborted signal rejects with AbortError.
  - Handler `getNeuronColours`:
    - for each layer, the RGBA equals `getUnitTile` level-0 RGBA re-ordered to neuron index order (parity), on the synthetic trace;
    - an unrecorded position gives `recorded: false`.
- [ ] **Step 2: Run** `pnpm --filter web exec vitest run src/brain src/trace`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Reuse `layerData`, `layerStats`, `isRecorded`, the `pct` selection and `colourise` from `handlers.ts`.
  - Content positions come from token roles, the same mask the overview uses.
  - Colouring for `getNeuronColours` runs on the raw row: neuron-index order, with no `layoutGrid` or pooling.
  - With `dimTemplates` set and a template position, use `dim: 0.35`.
- [ ] **Step 4: Run** the tests, then `pnpm --filter web typecheck`. Expected: PASS.
- [ ] **Step 5: Commit** with the message `Add brain layout and neuron colour worker APIs`.

### Task 2: Brain geometry, camera, picking and WebGL2 renderer

**Files:**
- Create: `apps/web/src/brain/geometry.ts`, `camera.ts`, `pick.ts`, `renderer.ts`, plus `geometry.test.ts`, `camera.test.ts`, `pick.test.ts`, `renderer.test.ts`

**Interfaces (all pure except `renderer.ts`):**
- `geometry.ts`:
  - `BRAIN = { rx: 1.0, ry: 0.75, rz: 1.35 }` gives the ellipsoid radii. z is the front-to-back axis: block 0 at z = −rz·0.85, the last block at +rz·0.85.
  - `slabZ(layer: number, layers: number): number`.
  - `sheetPoint(layer, layers, u, v, jitter): [x, y, z]`: maps disc coords (u, v) into the ellipse cross-section at `slabZ`, scaled by `sqrt(1 − (z/rz)²)`. The centre bulges +0.08·(1 − u² − v²) along z toward the front, and the jitter (±0.02) is added on z.
  - `placeholderUV(layer: number, index: number): [number, number]`: a deterministic hash spiral (golden-angle by index) inside the disc.
  - `buildPositions(widths: (number | null)[], layouts: (Float32Array | null)[]): Float32Array`: `3 × total` floats, in point order. A null layout uses the placeholder. Jitter is seeded by `(layer, index)`.
- `camera.ts`:
  - `OrbitCamera { yaw; pitch; distance }`.
  - `defaultCamera(): OrbitCamera` gives yaw 0.6, pitch 0.25 and a distance that fits the envelope at a 45° FOV.
  - `viewProj(cam, aspect): Float32Array` is a 4×4 column-major matrix.
  - `orbit(cam, dx, dy)`: pitch is clamped to ±1.4 rad.
  - `zoom(cam, factor)`: distance is clamped to [1.2, 12].
  - `fit(): OrbitCamera` is the same as the default.
  - `focusOn(cam, p: [x, y, z]): OrbitCamera` turns the yaw and pitch to face the point and sets the distance to 2.2.
- `pick.ts`:
  - `projectAll(positions, m, w, h, out: Float32Array)` writes screen x and y in CSS px, and NaN behind the camera.
  - `nearest(screen: Float32Array, x, y, maxPx = 8): number` returns the point index or −1. It uses a 32-px bucket grid built per projection.
- `renderer.ts`: `class BrainRenderer`.
  - `constructor(canvas: HTMLCanvasElement)` throws `Error("webgl2")` when it can't get a context.
  - `setPositions(positions: Float32Array, from?: Float32Array, easeMs?: number)`. Easing is done in the vertex shader with `mix(from, to, t)`.
  - `setColours(layerOffset: number, rgba: Uint8ClampedArray)` writes texels with `texSubImage2D` into the 2048-wide texture. Rows are partial at the edges.
  - `setGrey(layerOffset, count)`.
  - `setHighlight(selected: number, hovered: number)` draws rings through a second tiny draw.
  - `render(cam: OrbitCamera, now: number): boolean` returns true while an ease is running.
  - `resize(w, h, dpr)`.
  - `destroy()` frees every GL object.
  - Point size scales with distance, clamped to [1.5, 6] device px.
  - Shaders are inline GLSL strings, so there is no eval and the CSP is unchanged.
  - `packIndex(i): [x, y]` (texel coordinates) is exported pure and tested.

- [ ] **Step 1: Write failing tests:**
  - Every `sheetPoint` lies inside the ellipsoid, x²/rx² + y²/ry² + z²/rz² ≤ 1.05, over 1,000 random (u, v) for layers 0 and 25 of 26.
  - `slabZ` is monotonic.
  - `placeholderUV` is deterministic, inside the disc, and distinct for 1,000 indices.
  - `buildPositions` gives the right length and order (layer 1's first point follows layer 0's last), with null-layout fallback.
  - Camera clamps hold, and `viewProj` maps the origin to clip-space centre.
  - `nearest` finds a planted point within 8 px, gives −1 beyond 8 px, ignores NaN entries, and picks the closest among ties.
  - `packIndex(0) = [0, 0]`, `packIndex(2048) = [0, 1]`, `packIndex(4095) = [2047, 1]`.
  - Renderer: in jsdom, `new BrainRenderer(canvas)` throws `webgl2` (no context).
- [ ] **Step 2: Run** `pnpm --filter web exec vitest run src/brain`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the tests, then typecheck. Expected: PASS.
- [ ] **Step 5: Commit** with the message `Add brain geometry, orbit camera, picking and WebGL2 point renderer`.

### Task 3: View switcher, captions and hints (store and chrome)

**Files:**
- Modify: `apps/web/src/workspace/store.ts`, `keyboard.ts`, `Workspace.tsx`, `TopBar.tsx`, `workspace.css`, `apps/web/src/atlas/AtlasCanvas.tsx` (pause when hidden), and their tests. Also `apps/web/src/app/debug.ts` if a view field is exposed.
- Create: `apps/web/src/workspace/ViewSwitcher.tsx`, `ViewCaption.tsx`, `webgl.ts` (`hasWebGL2(): boolean`, cached), plus tests.

**Interfaces:**
- Produces:
  - store: `view: View`, `setView(v: View): void` (through `withViewTransition`), and `toggleView()` keeps its meaning for Layers ⇄ Neurons and goes Brain → Layers;
  - the initial view is `hasWebGL2() ? "brain" : "overview"`;
  - `camCommand` stays unchanged and is consumed by whichever canvas is active.
- Workspace renders `<ViewSwitcher>` in the toolbar in place of the O toggle chip, plus `<ViewCaption view>` with the hint under the toolbar.
- The stage holds the Pixi canvas, hidden when `view === "brain"`, and a placeholder slot `<div data-brain-slot>`. Task 4 mounts `BrainCanvas` in that slot.
- Pausing the engine while hidden: add `AtlasEngine.setActive(active: boolean)`. It stops the ticker and stops issuing requests when inactive, and on activation it wakes and resizes.

- [ ] **Step 1: Write failing tests:**
  - store: `setView("units")` sets the view, calls `withViewTransition` (mocked) and clears hover;
  - `toggleView` from brain goes to overview, from overview to units, and from units to overview;
  - the default view is `"brain"` when `hasWebGL2` is mocked true, and `"overview"` when false;
  - keyboard: 1/2/3 call `setView` with brain, overview and units; O calls `toggleView`; the keys are ignored while typing in an input;
  - `ViewSwitcher`: three radio-like buttons with `aria-pressed`; the Brain button is disabled with title `Needs WebGL2` when unavailable;
  - `ViewCaption`: renders the exact caption per view; the hint shows once, and after clicking Dismiss sets `localStorage["na.hint.<view>"]` and stays hidden on remount.
- [ ] **Step 2: Run** `pnpm --filter web exec vitest run src/workspace`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Hint copy, one line each:
    - Brain: `Try: press play and watch the cloud light up, then click a dot.`
    - Layers: `Try: click a bright cell to jump to that block and token.`
    - Neurons: `Try: hover a cell, then use Go to peak in the inspector.`
  - Update existing e2e helpers and specs so they start in the view they assume. Press `2` after opening if a spec expects the overview, or set the view through the helper.
- [ ] **Step 4: Run** `pnpm --filter web exec vitest run && pnpm --filter web typecheck && pnpm --filter web e2e`. Expected: PASS.
- [ ] **Step 5: Commit** with the message `Add Brain · Layers · Neurons switcher, captions and first-visit hints`.

### Task 4: BrainCanvas — wiring the renderer to the recording

**Files:**
- Create: `apps/web/src/brain/BrainCanvas.tsx`, `apps/web/src/brain/controller.ts`, `apps/web/src/brain/controller.test.ts`, `apps/web/src/brain/brain.css`
- Modify: `apps/web/src/workspace/Workspace.tsx` (mount in the brain slot), `apps/web/src/app/debug.ts` (add `brain()`)

**Interfaces:**
- `controller.ts`: `class BrainController`, testable with a fake renderer and a fake provider.
  - `constructor(provider: TraceProvider, summary: TraceSummary, renderer: BrainRendererLike, opts: { now(): number; reducedMotion(): boolean })`.
  - `setKind(kind)`: aborts in-flight requests and restarts the layout from block 0 if the `(trace_id, kind)` cache misses.
  - `setColourParams({ position, transform, palette, scaleMode, dimTemplates })`:
    - serves from the 8-entry cache, otherwise fetches;
    - drops responses whose request is no longer the latest;
    - prefetches position+1.
  - `layoutProgress(): { done: number; total: number; tooFew: number[] }`.
  - `pointToCell(i): { layer; unit } | null` and `cellToPoint(layer, unit): number`.
  - `destroy()`.
- `BrainCanvas.tsx`:
  - It owns the canvas, renderer, camera, controller and the render loop. The loop runs only while the view is active and something is animating (ease, auto-rotate, input).
  - Pointer drag orbits and wheel zooms. A double-click on empty space fits; a double-click on a point opens Neurons focused on it.
  - Hover sets the store hover with the same `Cell` shape the engine uses. Click sets the selection.
  - `camCommand`: `fit`, `zoomIn`/`zoomOut` (×1.25), and `focus` on the selection.
  - Layer labels (`Block N`) are absolutely positioned HTML, at most one per layer, placed at each slab's projected top edge and hidden behind the camera. Clicking one sets the view to `units` and focuses that layer's first neuron.
  - The status line reads `Arranging neurons… {done}/{total} layers`. It is hidden when done. Too-few-token notes appear here too.
  - If the renderer throws `webgl2`, it shows `Brain view needs WebGL2.` and switches the view to `overview`.
- `__naDebug.brain(): { points: number; laidOut: number; layers: number; hovered: number; selected: number; colouredPosition: number | null; rotating: boolean; clientOf(layer: number, unit: number): { x: number; y: number } | null } | null`.

- [ ] **Step 1: Write failing controller tests:**
  - The layout is requested layer by layer, in order. `setKind` mid-layout aborts and restarts. A second `setKind` back to the first kind reuses the cache with no new requests.
  - Stale colours: two `setColourParams` calls in a row, where the first response resolves after the second → the renderer receives only the second position's colours.
  - The cache serves a revisit with no request, and evicts after 8 positions. The prefetch of position+1 happens.
  - Unrecorded layers call `setGrey`.
  - `pointToCell` and `cellToPoint` round-trip across a layer boundary.
- [ ] **Step 2: Run** `pnpm --filter web exec vitest run src/brain`. Expected: FAIL.
- [ ] **Step 3: Implement** the controller and `BrainCanvas`, and mount them.
- [ ] **Step 4: Manual check in Chromium:**
  - Use a Playwright script with `reducedMotion: "no-preference"` against `pnpm --filter web preview`, with the tiny synthetic example and a Gemma recording (`apps/web/public/examples` can be filled from release `recordings-v1` with `gh release download recordings-v1 --repo chakri68/neural-atlas -D <dir> -p capital.natlas`; never commit it).
  - Verify the following:
    - the cloud renders;
    - the layout progress reaches done;
    - stepping recolours;
    - hover shows the hover card;
    - click selects;
    - pressing 3 shows the same neuron selected.
  - Save screenshots to /tmp/claude-1000/s/904825840201/scratchpad/ and report the median orbit frame time.
- [ ] **Step 5: Run** the full web checks. Expected: PASS.
- [ ] **Step 6: Commit** with the message `Render the brain view: layout, colours, orbit, hover and selection`.

### Task 5: Brain e2e, perf case and docs

**Files:**
- Create: `apps/web/e2e/brain.spec.ts`
- Modify: `apps/web/e2e/perf.spec.ts` (opt-in Brain case), `apps/web/src/docs/pages/reading-the-atlas.md`, the docs page that lists keyboard shortcuts, and `README.md` (one line on the brain view)

- [ ] **Step 1: Write `brain.spec.ts`** against the tiny synthetic example:
  - Opens in Brain; `__naDebug.brain().points` equals the sum of the layer widths; `laidOut` reaches `layers` (or the too-few-tokens note shows).
  - Rapid stepping: press ArrowRight to the last recorded token; `colouredPosition` polls to the final position.
  - Hover and select: use `clientOf(layer, unit)` to hover, which shows the hover card naming that block and neuron; click it, then press 3, and the inspector shows the same block and neuron with Neurons active.
  - Switching to Layers (2) during layout is immediate, with no console errors.
  - Under reduced motion, `rotating` stays false after 4 s idle. With motion on, it is true after 4 s idle.
  - Without WebGL2, emulated with an init script that makes `getContext("webgl2")` return null, the recording opens in Layers and the Brain button is disabled with `Needs WebGL2`.
- [ ] **Step 2: Perf case**, opt-in like the existing perf spec, on a Gemma recording from the release:
  - median frame time while orbiting is under 16.7 ms;
  - the layout finishes in under 5 s;
  - step-to-coloured is within the existing unit-step budget.
  Record the numbers in the report.
- [ ] **Step 3: Docs:**
  - "Reading the atlas" gets a **Brain view** section: what the shape means and doesn't mean, how positions are computed (profiles over sampled tokens, top two principal components, spread to fill each sheet), and that colours match the Neurons view.
  - Rename the view names everywhere in the docs to Brain · Layers · Neurons.
  - Shortcuts: 1/2/3, and O.
- [ ] **Step 4: Run** `pnpm -r typecheck && pnpm -r test && pnpm format:check && pnpm --filter web build && pnpm --filter web e2e`, and the brain spec with `--repeat-each 3`.
- [ ] **Step 5: Commit** with the message `Add brain view e2e, perf case and docs`.
