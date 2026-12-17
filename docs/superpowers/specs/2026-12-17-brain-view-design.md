# Brain view and clearer canvas views — design

Status: approved in conversation on 2026-12-17. The user said the canvas views aren't intuitive and asked for a view where the neurons are spread out like a hypothetical brain. They then approved the proposal below as written ("sounds right, run with it"). Calls marked *(my call)* are mine and are open to correction.

## Intent

Today a recording opens on an abstract grid: layers × tokens, then neuron grids in index order. Newcomers don't know what they are looking at or where to look. The viewer's own docs warn that grid position means nothing. The goal is a view that feels like looking into a mind thinking, without lying about the data:

- Neurons sit in a 3D brain-shaped cloud.
- Neurons that behave alike sit together.
- The cloud lights up token by token.

The existing views stay, as close-ups.

## Goals

- A **Brain view**, and recordings open in it. It is a rotatable 3D point cloud: one point per MLP neuron, for every layer of the selected tensor kind.
  - Each layer is a curved sheet. Sheets stack from the input side (block 0) to the output side (last block), inside a brain-like ellipsoid envelope.
  - Inside a sheet, a neuron's place reflects how it behaves across the recording's tokens. Neurons with similar activation profiles sit near each other.
  - Points are coloured with the same amber palette, transform and scale as the grids, at the selected token. Stepping or playing through tokens lights the cloud up.
  - Hovering a neuron shows the same hover card as today. Clicking selects it, and the inspector shows the same details as today.
  - Clicking a layer's label, or double-clicking a neuron, opens that layer in the neuron grid view, focused on that neuron.
- **Clearer views:**
  - A visible three-way view switcher with plain names: **Brain · Layers · Neurons**. "Layers" is today's overview; "Neurons" is today's units view.
  - A one-line caption under the toolbar for each view, saying what you are looking at.
  - A dismissible first-visit hint per view, saying what to try first.
- **Honesty:**
  - The Brain caption says the shape is illustrative and that position shows which neurons behave alike in this recording. It is not anatomy, and not the model's real structure.
  - The docs explain how positions are computed.

## Non-goals

- No change to the `.natlas` format, and no re-capture of recordings. Positions are computed in the browser from the recording.
- No attention or residual views. No connections drawn between neurons: the model has weights between them, but the recording doesn't hold them.
- No VR, physics or particle effects.

## Anti-goals (a failure even if it "works")

- Implying anatomy, or implying that position is meaningful beyond "behaves alike in this recording".
- A brain view that blocks the viewer. The layers and neurons views must be usable at once, while positions are still being computed.
- Jank: stepping tokens in the brain view must keep up as well as the neuron grids do. Orbiting must stay smooth on an integrated GPU with ~180k points (Gemma 3 1B: 26 × 6,912).
- Breaking reduced motion: no auto-rotation, and instant view changes, when reduce-motion is on.
- A new runtime dependency or a CSP change *(my call: raw WebGL2, see Approaches)*.

## Constraints

- Everything stays in the browser. The site never runs models.
- Works offline once the recording is loaded. Data shown is verified, as today.
- The colours of a neuron at a token are identical in the Brain and Neurons views. Both reuse the same per-layer, per-position colour data (the level-0 tile RGBA the engine already builds).
- Without WebGL2, the Brain option shows "Needs WebGL2" and the recording opens in Layers.
- Recordings up to ~75 MB and up to a few hundred tokens: the layout must finish in a few seconds on a laptop and must never freeze the UI. It runs in a worker.

## Approaches considered

Rendering the cloud:

1. **Raw WebGL2 point renderer in its own canvas (chosen, my call).** One `gl.POINTS` draw for ~180k points. The vertex shader does rotation and projection, and per-point colour comes from a texture updated per token. About 300 lines, no dependency, CSP-safe, and easy to test in isolation.
2. **three.js.** A well-trodden 3D path with orbit controls for free. But it adds a ~150 kB dependency and a second scene graph next to Pixi, for something one shader does.
3. **PixiJS with a CPU projection to 2D each frame.** It reuses the stack, but projecting 180k points per frame on the CPU won't hold 60 fps while orbiting.

Placing neurons in a sheet:

1. **Principal components of activation profiles (chosen).**
   - Each neuron's profile is `log1p(|v| / p50)` over up to 64 evenly sampled content positions, z-scored per neuron.
   - Its first two principal components are found by power iteration on the 64×64 covariance.
   - These are rank-mapped so the sheet fills evenly (no dense blob at the centre).
   - Cheap (milliseconds per layer), deterministic, and explainable in one docs paragraph.
2. **UMAP or t-SNE.** Nicer clusters, but seconds to minutes per layer for 6,912 points × 26 layers in JS, and non-deterministic. Rejected for now; it could be a later "refine layout" option.
3. **Random or index-based placement.** Pretty but meaningless, which is exactly what the anti-goals forbid.

## Design details (decided)

- **Shape.**
  - The envelope is an ellipsoid. Its long axis runs front (block 0) to back (last block) *(my call)*.
  - Each layer is a slab across that axis, gently curved like a cortex fold: the sheet's centre is pushed outward a little.
  - The sheet's 2D layout is mapped into the ellipse cross-section at that depth.
  - Small per-neuron jitter in depth gives the sheet some thickness.
- **Interaction.**
  - Drag to orbit, wheel or pinch to zoom, double-click empty space to reset.
  - While idle, the cloud rotates slowly. It stops on any input and never rotates under reduced motion.
  - The toolbar's Fit (F) and zoom +/− work here too.
- **Picking.** On pointer move, at most once per frame, project the points on the CPU and find the nearest one within 8 px of the cursor. That is ~180k multiply-adds, a few ms. Use a coarse screen grid to skip far points *(my call)*.
- **Selection.** The selected neuron gets a ring. Hovering over a layer highlights its sheet subtly.
- **Layer labels.** "Block N" labels float at the edge of each sheet. Clicking one opens Neurons at that layer.
- **Progressive layout.**
  - Before a layer's layout is ready, its points sit at a deterministic placeholder position inside its slab, drawn dim.
  - When the layout lands, points ease to their place (180 ms, instant under reduced motion).
  - A small status line says "Arranging neurons… 12/26 layers".
  - The finished layout is cached in memory for the session.
- **Colour.** Each layer uses its level-0 RGBA tile at the selected position, from the same texture cache and verification path as the Neurons view. Layers that are not recorded at that position show as dim grey points, never as zero.
- **View switcher.**
  - The segmented control replaces the O toggle chip.
  - Keys **1 / 2 / 3** pick Brain / Layers / Neurons.
  - **O** still toggles between Layers and Neurons. In Brain view, O goes to Layers.
- **Captions** (exact copy is the builder's, within these meanings):
  - Brain: illustrative shape; each dot is a neuron; nearby dots behaved alike in this recording; brightness is the value at the selected token.
  - Layers: one row per block, one column per token; brightness summarises the block.
  - Neurons: every neuron in each block at the selected token; grid position is just index order.
- **First-visit hints.** One short "Try: …" line per view, dismissible, with dismissal remembered in `localStorage`.
- **Docs.** "Reading the atlas" gets a Brain view section: how positions are computed, and what they don't mean. The shortcuts page lists 1/2/3.

## Left to the builder

- Shader details, buffer layout, and the exact ellipsoid proportions and curvature.
- The picking acceleration structure, label placement, and caption and hint copy (within the meanings above).
- How the layout worker gets profile data: from raw chunks via the existing provider and RPC, or from the level-0 tiles.
- How the e2e tests assert the brain view. A debug hook like `__naDebug.brain()` returning point count, layout progress and the selected or hovered neuron is fine.

## Builder questions settled *(all my calls, after a builder read-through)*

1. **Colour data per step.**
   - Add a new provider method, `getNeuronColours({ kind, position, transform, palette, scaleMode, dimTemplates })`.
   - In one RPC it returns, for every layer, RGBA bytes in **neuron-index order** (`width × 4`), plus a `recorded` flag per layer.
   - It is computed in the trace worker with the same colour function the unit tiles use, so a neuron's colour is identical in both views.
   - The Brain keeps its own small cache: the last 8 positions, plus a prefetch of the next position during playback or stepping. It doesn't share the engine's Pixi texture cache.
2. **Point ↔ colour mapping.**
   - Points are ordered layer by layer, then by neuron index.
   - Colours go into one RGBA8 texture 2048 texels wide. Point *i* reads texel *i*, and each step uploads it with a single `texSubImage2D`.
   - Tile pixel geometry and padding never come into it.
3. **Layout input.**
   - A new worker method, `getBrainLayout({ kind, layer })`, returns `Float32Array(2 × width)` sheet coordinates in [-1, 1], rank-mapped to fill a disc.
   - The worker computes them from **raw chunk values** for up to 64 evenly sampled **recorded content positions**. `p50` is the layer's content-position p50 from `stats.json`. PCA runs in the worker, so raw data never crosses to the main thread.
   - Layers are requested one at a time, block 0 first, and can be aborted.
4. **Kind and missing data.**
   - The Brain shows the current tensor kind (the store's `kind`). The layout is cached per `(trace_id, kind)`.
   - Changing transform, palette, scale or template dimming only recolours; it never re-lays out.
   - A layer not recorded at the selected position is drawn as dim grey points.
   - A layer with fewer than 2 recorded content positions keeps its placeholder layout. The status line says "Too few tokens to arrange block N".
5. **Mounting.**
   - `BrainCanvas` is its own `<canvas>` in the stage, beside the Pixi canvas. Both stay mounted; the inactive one is hidden and its render loop paused, so switching views doesn't rebuild either.
   - The store's `View` becomes `"brain" | "overview" | "units"`, with `setView(v)`. Internal names stay; the labels are Brain, Layers and Neurons.
   - Camera commands (`fit`, `zoomIn`, `zoomOut`, `focus`) go to whichever view is active, and Brain implements all four.
   - "Open in Neurons" sets the view to `units`, selects the neuron, and issues `focus`.
   - Hover and selection use the existing store fields, so the hover card and inspector work unchanged.
6. **Default view.** Brain is the default view when WebGL2 is available, otherwise Layers. Existing e2e helpers switch to the view each spec needs, by key, explicitly.
7. **Tests and performance.**
   - Headless Chromium already renders the Pixi canvas (SwiftShader), so the Brain gets real e2e coverage through `__naDebug.brain()`. That hook returns `{ points, laidOut, layers, hovered, selected, colouredPosition, rotating }`.
   - Layout math (profiles → PCA → rank map) and the colour packing are unit-tested in pure TypeScript.
   - The opt-in perf spec gains a Brain case on a Gemma recording:
     - median frame time while orbiting is under 16.7 ms on the dev machine;
     - step-to-coloured time is within the existing unit-step budget;
     - the full layout finishes in under 5 s.
8. **Small calls.**
   - Placeholder positions are seeded from `(layer, index)`.
   - In-flight layout requests are aborted when the recording or kind changes.
   - The layout cache lives for the session only.
