# M8 Brain Shape Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the M7 egg of stacked discs into a stylised brain-shaped shell. Blocks become separate bands divided by grooves, and active neurons stand out.

**Architecture:**
- `geometry.ts` gets a new mapping from (layer, disc u/v) to a point on a brain shell band. The `buildPositions` signature does not change.
- `labels.ts` and `camera.ts` follow the new geometry.
- The renderer's point shader gains value-weighted size and alpha, a depth fade, and a hovered-band uniform.
- BrainCanvas feeds the hovered block to the renderer.

**Tech Stack:** TypeScript, raw WebGL2, Vitest, Playwright.

**Spec:** `docs/superpowers/specs/2026-12-17-brain-shape-design.md`. The M7 spec `2026-12-17-brain-view-design.md` applies wherever this one is silent.

## Global Constraints

- Point RGB stays byte-identical to `getNeuronColours` output. No per-block hue.
- No new dependencies and no CSP change.
- **Kept from M7:** `buildPositions(widths, layouts)`, point order (layer, then index), picking, controller and store behaviour.
- Copy stays exact, apart from the one change below. The legend note becomes `Colours match the Neurons view; far-side dots are dimmed.`
- The point size clamp becomes [1.0, 4.0] CSS px × dpr, replacing the M7 [1.5, 6] ruling.
- **Cerebellum blocks:** `C = max(1, round(L·0.12))` when L ≥ 2, otherwise 0.
- **Grooves:** 15% of each band's length is left empty on each side.
- **Midline:** hemispheres are offset ±0.05 in x, and no point has |x| < 0.04 on the cerebrum's upper half (y > 0).
- **Shell:** every point lies 0–6% inward of the surface along its radial direction.
- Reduced motion is unaffected. No new animation, except that the highlight change applies on the next frame.

## Review Focus

1. Disc neighbours must stay 3D neighbours within a band. The inverse concentric map must have no seams except the disc centre. If continuity breaks, "close = alike" is false.
2. Bands for L = 1, 2, 3 and for L = 26 must be valid. Small L must not produce NaN, empty cerebrum or negative lengths.
3. Unrecorded (null-width) layers keep their band slot, so other blocks don't shift when one is missing.
4. Depth fade and value weighting must not make grey "not recorded" points invisible.
5. The hovered band highlight must clear on pointer leave and on deactivate.

---

### Task 1: Brain-shaped geometry

**Files:**
- Modify: `apps/web/src/brain/geometry.ts`, `geometry.test.ts`, `labels.ts`, `labels.test.ts`, `camera.ts`, `camera.test.ts`
- Modify (only if a test pins the old shape): `pick.test.ts`, `controller.test.ts`

**Interfaces:**
- **Keeps:** `buildPositions(widths: (number|null)[], layouts: (Float32Array|null)[]): Float32Array`, `placeholderUV`, `BRAIN` (as bounding radii; values may change).
- **Produces:**
  - `bandPoint(layer, layers, u, v, depth01): [x, y, z]`. This replaces `sheetPoint`: delete `sheetPoint` and `slabZ`, or keep them only if still used.
  - `bandOf(layer, layers): { part: "cerebrum" | "cerebellum"; z0: number; z1: number }`, the band's extent along its part's front→back axis with the grooves already removed.
  - `concentricSquare(u, v): [a, b]`, the inverse Shirley–Chiu map from disc to square.
  - `labelAnchors(layer, layers)`, or whatever `labels.ts` needs, to sample a band's rim.
- **Camera:** `fit` bounds come from `BRAIN` or the computed extents.

- [ ] **Step 1: write failing tests in `geometry.test.ts`**
  - `concentricSquare` inverts `rankToDisc`'s forward map (round trip within 1e-6 on a grid). Disc points a small distance apart map to square points within a bounded distance, except near the centre.
  - `bandOf`:
    - For L = 26, bands are ordered, disjoint and separated by a groove (≥ 0.15·length on each side).
    - The last 3 bands are cerebellum.
    - For L = 1 there is one cerebrum band, and no cerebellum.
    - L = 2 and L = 3 are valid, with finite values.
  - `bandPoint`:
    - It is deterministic.
    - For a band in the cerebrum, no point with y > 0 has |x| < 0.04.
    - Every point lies within the shell: its distance to the surface along the radial direction is between 0 and 6% of the surface radius. Expose a `surfaceRadius` helper if needed for this test.
    - Points on two neighbouring bands never interleave along the band axis.
  - **Continuity:** for a layer, 200 random disc pairs at distance < 0.02 map to 3D points closer than 0.15.
  - `buildPositions`:
    - It handles null widths and keeps the band slots, so layer 5's points are the same whether layer 4's width is null or not.
    - It contains no NaN.
- [ ] **Step 2:** Run `pnpm --filter web exec vitest run src/brain/geometry.test.ts`. Expected: FAIL.
- [ ] **Step 3: implement per the spec's Approach section.**
  - The square's `a` axis wraps around the coronal cross-section from the left hemisphere's lower edge, over the top, to the right hemisphere's lower edge. Leave a midline gap.
  - The `b` axis runs along the band.
  - `depth01` comes from the existing per-point hash jitter, which picks the shell depth.
  - Folds: a deterministic sum of sines, radial amplitude ≈ 0.03.
- [ ] **Step 4:** Update `labels.ts` so labels anchor on band rims, keeping stride and clash, then update `labels.test.ts`. Update the camera fit and its test.
- [ ] **Step 5:** Run `pnpm -r typecheck && pnpm --filter web test`. Expected: PASS.
- [ ] **Step 6: screenshots in Chromium**, with the dev server and a Gemma recording from release `recordings-v1` opened via the file input (never commit it). Save to `/tmp/claude-1000/s/904825840201/scratchpad/`:
  - `m8-t1-default.png`, the default camera;
  - `m8-t1-side.png`, after orbiting to a side view;
  - `m8-t1-top.png`, after orbiting to a top view.

  The shape must read as a brain, with visible hemispheres and grooves. Tune the shape by eye and record the final constants in the report.
- [ ] **Step 7:** Run the full checks, then commit.

### Task 2: Contrast and band highlight

**Files:**
- Modify: `apps/web/src/brain/renderer.ts`, `renderer.test.ts`, `BrainCanvas.tsx`, `BrainCanvas.test.tsx`, the legend note (wherever "Colours match the Neurons view." lives), `apps/web/src/docs/pages/reading-the-atlas.md`, and `apps/web/e2e/brain.spec.ts` if the copy is asserted.

**Interfaces:**
- `BrainRendererLike.setGroups(groups: Uint16Array): void` sets a group id per point, in point order. M8 uses the block index. M9 will pass part ids, so highlighting must work on non-contiguous groups. Store the ids in an R16UI texture or a vertex attribute.
- `BrainRendererLike.setBand(group: number | null): void` highlights one group id. Add both to the fake renderer in the tests.
- The `__naDebug.brain()` hook gains `band: number | null`, the hovered block.

- [ ] **Step 1: write failing tests.**
  - BrainCanvas calls `setGroups` with block ids once per layout, and calls `setBand(l)` when a neuron of block l is hovered, and when label l is hovered or focused.
  - It calls `setBand(null)` on pointer leave, label blur and deactivate.
  - The legend note copy is exact.
  - Add a renderer unit test for any pure helper you extract, such as a `valueWeight(lum)` mirror of the shader curve: at 0 it gives [0.55, 0.35], at 1 it gives [1, 1], and it is monotonic.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3: shader changes.**
  - Size clamp [1.0, 4.0] × dpr.
  - Luminance-weighted size and alpha via smoothstep: 0 → (0.55, 0.35), 1 → (1, 1). Grey points (the unrecorded flag) are exempt.
  - Depth fade to 0.35× at the far side of the bounds, using view depth.
  - Band uniform: points whose group equals the band get alpha 1.0× and size +25%; all other points get alpha 0.6×. With no band set, no change.
  - Premultiplied blending stays.
- [ ] **Step 4: wire BrainCanvas.**
  - Pass the hovered block from the point hover and the label hover/focus.
  - Clear the band on leave and on deactivate.
  - Update the legend note.
  - In docs, describe the shape and say what it does not mean: the shape is decoration; the band order is block order, front to back, with the last blocks in the cerebellum; colours match Neurons; far-side dots are dimmed; dots are size-weighted by value.
- [ ] **Step 5:** Run the full checks: `pnpm -r typecheck && pnpm -r test && pnpm format:check && pnpm --filter web build && pnpm --filter web e2e`. Expected: PASS.
- [ ] **Step 6:** Save Chromium screenshots `m8-t2-default.png` and `m8-t2-hover.png` (hovering a band) on Gemma capital, playback at the token "Delhi". Bright neurons must visibly pop, and the hovered band must be distinct. Then commit.
