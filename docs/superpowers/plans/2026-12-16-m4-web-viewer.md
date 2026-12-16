# Milestone 4 — Static Web Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a static website (no backend, no inference) that opens `.natlas` recordings from a gallery or a local file. It shows a layer × token overview and per-token MLP neuron grids on a zoomable PixiJS canvas, with a timeline, replay, an exact-value inspector and offline docs, all in the Amber Phosphor Terminal theme.

**Architecture:** This is a pnpm workspace containing `apps/web` (Vite + React + TypeScript) and `packages/trace-schema` (the JSON Schemas from M3, plus generated TypeScript types).
- Archive work happens in a Web Worker: ZIP parsing, bounds checks, SHA-256, schema validation, safetensors decoding, pooling and colour mapping. The UI talks to it through a typed `TraceProvider`.
- The canvas is PixiJS v8 with pixi-viewport. Each layer grid is one small RGBA texture produced by the worker; the canvas never holds a Pixi object per neuron.
- React holds view state in a Zustand store. Bulk arrays never enter React state.

**Tech Stack:** Node 22, pnpm 10, TypeScript 5 (strict), React 19, Vite 7, Zustand 5, PixiJS 8, pixi-viewport 6, Ajv 8 (draft 2020-12), react-markdown (no raw HTML), @fontsource (JetBrains Mono, Press Start 2P), Vitest 3 (+ @testing-library/react, jsdom), Playwright (Chromium). Use the current release of each where these majors are outdated, and record the versions used in the report.

**Spec:** `docs/spec.md`, mainly these sections:
- §2.1 snapshot viewer;
- §3 UX, docs and visual language;
- §4 zoom levels and layout v1;
- §5 timeline;
- §6 metrics, scale and colour transform;
- §7 frontend;
- §8 tile ruling and Reader API;
- §11 rendering;
- §13 budgets;
- §14 security;
- §16 Phase 1 acceptance.

Theme: `docs/ui-theme.md`. Visual reference: `docs/design/Workspace.dc.html`, `Main.dc.html`, `Docs.dc.html` (static mockups with fake data; match their layout and tone, not their numbers). Colour decisions: `docs/visualisation-findings.md`. Format contract: `packages/trace-schema/schema/*.json` and `examples/fixtures/` (+ `expected.json`).

## Global Constraints

- **Commands:** run from the repo root: `pnpm install`, `pnpm -r typecheck`, `pnpm -r test`, `pnpm --filter web build`, and `pnpm --filter web e2e` (Playwright; Task 9 onward). All must pass at every commit, and the Python suite (`cd python && uv run pytest -q`) stays green. Use TDD for every logic task.
- **Formatting:** Prettier with defaults, checked by `pnpm format:check`. TypeScript is `strict: true` and `noUncheckedIndexedAccess: true`.
- **No network beyond the site's own origin.** No CDN fonts, analytics or external URLs at runtime. Fonts are self-hosted via @fontsource. The built site sets a CSP `<meta>`: `default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; connect-src 'self'`. Recording text is rendered as text only, never as HTML.
- **Routing:** hash routing (`#/`, `#/view`, `#/docs/<page>`), so the build works on GitHub Pages under any base path. Vite `base: './'`.
- **Theme tokens** (from `docs/ui-theme.md`, verbatim): `--bg #000000`, `--panel #0b0b0a`, `--panel-2 #000`, `--border #2b2925`, `--text #ece7da`, `--muted #8b8574`, `--accent #ffb000`, `--accent-dim #cc8a00`, `--warn #ff6a2b`. Pixel font for headings only, mono for everything else.
- **Palettes:**
  - **Sequential, `|value|`:** linear RGB interpolation through `[0,0,0] [38,20,4] [96,52,0] [166,100,0] [255,176,0] [255,231,170]` (the design mockup ramp). This is a 256-entry LUT.
  - **Diverging, signed:** black at 0. Positive uses the sequential ramp. Negative interpolates `[0,0,0] [30,28,25] [70,66,58] [139,133,116] [200,195,183] [236,231,218]` (a neutral warm grey). Luminance rises with |x| on both sides, and hue only separates the sign.
  - **Not recorded:** a hatched pattern (`#2b2925` stripes on `#0b0b0a`).
  - **Non-finite:** solid `#ff6a2b` with a ✕ marker at L3.
  - **Empty trailing grid cell:** fully transparent, never hatched.
- **Colour transforms:** these mirror `python/neural_atlas/analysis/stats.py:to_unit` exactly.
  - linear: `min(|x|/p99, 1)`.
  - symlog (default): `log1p(|x|/c)/log1p(ceil/c)`, with `c = p50` and `ceil = p99.9`, clipped to [0, 1]. If `p99.9 ≤ 0`, the ceiling falls back to max.
  - percentile: piecewise-linear interpolation of |x| over `[0, p1, p5, p25, p50, p75, p95, p99, p99.9, p100]` → `[0, .01, .05, .25, .5, .75, .95, .99, .999, 1]`, with a (0, 0) anchor.
  - Any zero scale gives 0.
  - The default scale is per layer, from `percentiles_content`, falling back to `percentiles_all` when null. "Compare layers" uses `shared_content_percentiles`.
- **Overview (L0):**
  - Cell value = `stats.layers[l].token_rms[p]`.
  - Row scale is symlog, with `c` = median and `ceil` = max of that row's RMS over content positions.
  - Template and special columns are dimmed to 35% opacity and excluded from the row scale (toggle "Show template tokens at full strength").
  - A null RMS is drawn as non-finite.
  - The unrecorded last token is a hatched column.
- **Units view (L2–L3):**
  - Layout v1: 128 columns; unit `i` sits at `(i % 128, floor(i/128))`. Layers are stacked top to bottom, layer 0 at the top, with a fixed 4-cell gap and a left label gutter.
  - LOD: cell projected ≥ 3 px gives full resolution (L3). Below that, max-|x| 2×2 pooling is applied repeatedly until a cell is ≥ 3 px (L2). Hysteresis is ±20%.
  - Pooled cells keep the sign of the max-|x| element. Any non-finite element makes the pooled cell non-finite. Empty cells never count as data.
- **Default metric:** `|value|` at the current token. A metric dropdown offers `|value|` and `signed value` (signed switches to the diverging palette). RMS and other aggregates appear only in the overview, and the legend names them.
- **Legend chip text** (exact format):
  - `Scale: per layer · symlog c = p50 {c}, top = p99.9 {top}`;
  - `Scale: per layer · linear top = p99 {top}`;
  - `Scale: per layer · percentile rank`;
  - "per layer" becomes "shared" with Compare layers on. Numbers use 3 significant figures.
- **First open:** open in the L0 overview (spec §4 default; ruling during execution), fit to the canvas with insets for overlays, select the first generated token, and show the dismissible notice *"Shows recorded activations, not explanations or causes."* until dismissed (localStorage key `na.notice.v1`, written on dismiss).
- **Plain-language labels:**
  - "MLP neurons" / `mlp.intermediate`;
  - "Reading your prompt" / prefill;
  - "Generating" / decode;
  - "Not recorded" for the unrecorded token or missing tensors;
  - "Block NN" for layer NN.
- **Keyboard:** Space play/pause; ←/→ previous/next token; +/− zoom; F fit; Esc clear selection; O toggle overview/units. Speed defaults to 4 tokens/s with options 1, 2, 4, 8.
- **Token display:** a leading space renders as `␣`, `\n` as `⏎`, `\t` as `⇥`, and other C0/C1 control characters as `·`. Special and template tokens are shown muted. Raw pieces are kept in tooltips.
- **Budgets (spec §13):**
  - The worker's decoded-chunk LRU is ≤ 256 MiB.
  - The GPU texture LRU is ≤ 128 MiB.
  - No archive parsing on the main thread.
  - `provider.close()` terminates the worker, and closing a recording destroys all of its textures.
- **Verification policy (spec §8/§14):** structural checks run on open: ZIP safety limits, required entries, schema validation, the schema major version and cross-entry checks. Each entry's SHA-256 is verified on first read, before its bytes are used. A background pass verifies everything else, and the status bar shows `Verifying n/N` and then `Verified`. Any failure stops rendering and shows the error screen. Limits match the M3 validator: ≤ 100,000 entries, JSON entries ≤ 64 MiB, total ≤ 4 GiB, a safetensors header ≤ 1 MiB, ZIP_STORED only, and no duplicate, absolute, `..` or backslash paths and no encrypted entries.
- **Error messages** (exact wording, plus details below them):
  - `This file isn't a valid Neural Atlas recording.`
  - `This recording was made by a newer version of Neural Atlas (format {v}). Update the viewer to open it.`
  - `This recording is damaged: {entry} doesn't match its checksum.`
- **Gallery:** `apps/web/public/examples/index.json`, generated by `apps/web/scripts/build-gallery.mjs`. Entries are `{id, title, file, model, checkpoint, revision, prompt_excerpt, tokens, size_bytes, provenance, license_note}`.
  - The tiny synthetic fixture is always bundled and shows a `SYNTHETIC` badge.
  - Real Gemma recordings are fetched from `import.meta.env.VITE_EXAMPLES_BASE` (default `./examples/`).
  - In dev, a Vite middleware serves `../../captures/gemma-3-1b-natlas/*.natlas` under `/examples/`.
  - Their licence note reads `Gemma 3 1B output, subject to the Gemma Terms of Use.`
- **Export:** "Export" downloads the original bytes unchanged, as a Blob of the opened File or fetched data with the original filename.

## Review Focus

- A token piece containing `<script>`, HTML entities, newlines or control characters must render visibly as text (with the substitutions above) everywhere it appears: timeline, inspector and hover card. Test in Task 6.
- Hovering or selecting the unrecorded last token must show "Not recorded" and the hatched state, never a value of 0. Test in Tasks 5 and 6.
- A chunk whose bytes fail SHA-256 on first read must stop rendering and show the damaged-recording error, never partially drawn data. Test in Task 3 (provider) and Task 9 (e2e).
- A layer narrower than 128 (the tiny fixture's width is 48) must leave the trailing cells transparent and not hover-able, with no hatching and no inspector entry. Test in Task 5.
- Opening a second recording, or returning to the landing page, must terminate the old worker and destroy every texture. Count live textures in a test hook (`window.__naDebug.textures()`). Test in Task 9.

---

### Task 1: Workspace scaffold, theme shell and schema types

**Files:**
- Create: root `package.json` (private; scripts `typecheck`, `test`, `format:check`), `pnpm-workspace.yaml` (`apps/*`, `packages/*`), `.prettierrc`, `.prettierignore` (python/, captures/, examples/fixtures/*.natlas, docs/design/), `tsconfig.base.json`.
- Create: `packages/trace-schema/package.json` (name `@neural-atlas/trace-schema`; exports `./schema/*.json` and `./types`), `packages/trace-schema/scripts/gen-types.mjs` (json-schema-to-typescript → `src/types.ts`), `packages/trace-schema/src/types.ts` (generated and committed), `packages/trace-schema/src/index.ts`, `packages/trace-schema/test/types.test.ts`.
- Create: `apps/web/` (Vite React TS): `index.html` (CSP meta, title "Neural Atlas"), `src/main.tsx`, `src/app/App.tsx` (hash router: Landing, Workspace, Docs), `src/app/theme.css` (tokens, scrollbars, focus ring, `.hatch`), `src/app/fonts.ts`, `vite.config.ts`, `vitest.config.ts`, `src/app/App.test.tsx`.
- Modify: `.gitignore` (node_modules, dist, playwright-report, test-results — check which exist), `README.md` (a "Web viewer" dev section).

**Interfaces:**
- Produces: the types `NatlasManifest`, `NatlasModel`, `NatlasTokens` (array of `TokenRecord`), `NatlasEvents`, `NatlasTensorIndex`, `NatlasStats` and `NatlasChecksums`, exported from `@neural-atlas/trace-schema`; schema JSON importable as `@neural-atlas/trace-schema/schema/manifest.schema.json`, and so on.
- Produces: `App` with routes `#/` → `<Landing/>` (placeholder heading "Explore a recording" / "Run your own model"), `#/view` → `<Workspace/>` placeholder, `#/docs/:page?` → `<Docs/>` placeholder.

- [ ] **Step 1: Failing tests:**
  - `types.test.ts`: running the generator into a temp file yields the committed `src/types.ts` exactly (drift check), and the valid fixture's `manifest.json` and `tokens.json` (read with a tiny STORED-zip helper or a committed JSON extract) type-check as the generated types, via a `satisfies` compile-time check plus a runtime Ajv validation.
  - `App.test.tsx`: `#/` renders both entry-point headings, `#/docs` renders a "Docs" heading, and `document.documentElement` has the `--accent` token value `#ffb000` from theme.css (jsdom: read the CSS text instead).
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement. Pin `packageManager: "pnpm@10.x"` in the root package.json.
- [ ] **Step 4:** Run `pnpm install && pnpm -r typecheck && pnpm -r test && pnpm format:check && pnpm --filter web build`; all pass. Then run `grep -r "fonts.googleapis\|http" apps/web/dist/index.html`: it must print nothing apart from the CSP/namespace text.
- [ ] **Step 5:** Commit: "Scaffold web workspace, theme shell and schema types".

### Task 2: Archive reader core (pure TypeScript)

**Files:**
- Create: `apps/web/src/trace/zip.ts`, `apps/web/src/trace/safetensors.ts`, `apps/web/src/trace/float16.ts`, `apps/web/src/trace/sha256.ts`, `apps/web/src/trace/validate.ts`, `apps/web/src/trace/archive.ts`, `apps/web/src/trace/errors.ts`.
- Test: `apps/web/src/trace/*.test.ts` (Node environment; fixtures read from `examples/fixtures/` via `fs` and wrapped as `Blob`).

**Interfaces:**
- Produces: `readCentralDirectory(blob: Blob): Promise<ZipEntry[]>`, where `ZipEntry` is `{name, offset, dataOffset, size, compressedSize, method, flags, crc32}`. It finds the EOCD and ZIP64 records within the last 64 KiB + 22 bytes, reads each local header to get `dataOffset`, and enforces the limits.
- Produces: `class NatlasArchive` with `static open(blob): Promise<NatlasArchive>`, which runs the structural checks only. It exposes `manifest, model, tokens, events, tensorIndex, stats, checksums`, `readEntry(name): Promise<Uint8Array>` (verifies SHA-256 on first read and caches the verdict), `readLayer(kind, layer): Promise<LayerValues>` and `verifyAll(onProgress): Promise<void>`. `LayerValues` is `{positions: number, width: number, data: Float32Array}`, row-major by position.
- Produces: `NatlasError` with `code: "invalid" | "version" | "damaged"`, `entry?: string`, `details: string[]`, and a `userMessage` that uses the exact Global Constraints wording.
- Produces: `decodeFloat16(bytes: Uint8Array): Float32Array` (handles subnormals, ±inf and NaN) and `sha256(bytes): Promise<string>` (`crypto.subtle`).
- `validate.ts` ports the M3 validator's structural and cross-entry rules from `python/neural_atlas/natlas/validate.py`. Read it and keep the same rule set. Schemas are validated with Ajv 2020 (`ajv/dist/2020`), with `allErrors: false`.

- [ ] **Step 1: Failing tests:**
  - `tiny-valid.natlas` opens. `tokens` deep-equals `expected.json.tokens`, `readLayer("mlp.intermediate", 0).data` at `[p*48+u]` equals `expected.json.layer0_values[p][u]` exactly for p<3 and u<8, and `stats.kinds["mlp.intermediate"].layers[0].percentiles_content` equals `expected.json.stats_headline.layer0_percentiles_content`.
  - `tiny-bad-checksum` opens structurally, but `readLayer` of the damaged layer rejects with `code: "damaged"` and the entry name, and `verifyAll` rejects too.
  - `tiny-bad-path` rejects on open with `code: "invalid"` and a detail containing "path".
  - `tiny-bad-version` rejects with `code: "version"`, and the message contains "format 2".
  - `tiny-bad-shape` rejects with "shape".
  - `decodeFloat16` gives exact results for 0x0000, 0x8000, 0x0001 (subnormal 5.96e-8), 0x3c00 (=1), 0x7bff (65504), 0x7c00 (inf), 0xfc00 (−inf) and 0x7e00 (NaN).
  - Hostile inputs (`random bytes`, a truncated valid file at 4 cut points, an empty file) reject with `code: "invalid"` and never throw anything else.
  - A crafted `[{}…]` tokens.json of about 1 MiB (built with a test helper that rewrites the ZIP) is rejected in under 2 s.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement. Read entries with `blob.slice(start, end).arrayBuffer()`, never the whole file.
- [ ] **Step 4:** Run the full checks; all pass.
- [ ] **Step 5:** Commit: "Add TypeScript natlas archive reader".

### Task 3: Colour module and cross-language golden

**Files:**
- Create: `apps/web/src/atlas/colour.ts`, `apps/web/src/atlas/colour.test.ts`, `python/scripts/make_colour_golden.py`, `examples/fixtures/colour-golden.json`, `python/tests/test_colour_golden.py`.

**Interfaces:**
- Produces: `type Transform = "linear" | "symlog" | "percentile"`, `type Palette = "sequential" | "diverging"`, and `toUnit(absx: number, transform: Transform, pct: number[]): number`, which mirrors `to_unit`. `pct` is the 9-level array.
- Produces: `buildLut(palette): Uint8Array` (256×4 for sequential, 512×4 for diverging, negative half first), and `colourise(values: Float32Array, out: Uint8ClampedArray, opts: {transform, palette, pct, dim?: number}): void`. It writes RGBA, with transparent cells for `NaN`-marked empty slots (see Task 4) and the non-finite colour for ±inf/NaN data.
- Produces: `overviewRowScale(rms: (number|null)[], contentMask: boolean[]): {c: number, top: number}` and `legendText(...)`, which give the exact Global Constraints strings.

- [ ] **Step 1: Failing tests:**
  - `make_colour_golden.py` writes 200 seeded |x| values × 3 transforms × 3 pct sets (one real layer from the tiny fixture's stats, one with p50 = 0, and one all-zero) with the Python `to_unit` outputs. `test_colour_golden.py` checks that the committed file is up to date.
  - `colour.test.ts`: `toUnit` matches every golden value within 1e-6.
  - LUT endpoints: sequential[0] = (0,0,0), sequential[255] = (255,231,170), diverging negative end = (236,231,218), and diverging centre = black.
  - Luminance is non-decreasing along each half.
  - `legendText` produces the exact strings for the symlog, linear and percentile cases and for shared mode.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full checks (TS and Python); all pass.
- [ ] **Step 5:** Commit: "Add colour transforms with Python golden check".

### Task 4: Worker and TraceProvider

**Files:**
- Create: `apps/web/src/trace/worker.ts` (the worker entry), `apps/web/src/trace/rpc.ts` (typed request/response over `MessagePort` with transfer lists and AbortSignal → cancel messages), `apps/web/src/trace/provider.ts` (the `TraceProvider` interface + `ArchiveTraceProvider`), `apps/web/src/trace/cache.ts` (byte-budget LRU), `apps/web/src/trace/pool.ts` (layout-v1 grid + max-|x| pooling), `apps/web/src/trace/rank.ts`.
- Test: `apps/web/src/trace/{rpc,cache,pool,rank,provider}.test.ts`. The provider is tested with an in-process "worker" (the same handler wired over a `MessageChannel`).

**Interfaces:**
- Produces: `interface TraceProvider`. It follows spec §8 adapted to the tile ruling:
  - `open(source: Blob, name: string): Promise<TraceSummary>`. `TraceSummary` is `{manifest, model, tokens, events, stats, coverage}`, where `coverage` is `{kinds: string[], recordedPositions: number, metrics: ("abs"|"signed")[]}`.
  - `getUnitTile(req: {kind, layer, position, level, transform, palette, scaleMode: "layer"|"shared", dim?}, signal?): Promise<{width, height, rgba: Uint8ClampedArray}>`. Level 0 is full resolution, and level k is 2^k pooled. The grid has 128 columns, `ceil(width/128)` rows and transparent trailing cells.
  - `getOverviewTile(opts): Promise<{width: positions, height: layers, rgba}>`.
  - `getActivation({kind, layer, position, unit}): Promise<{value: number, rank: number, of: number} | {notRecorded: true}>`. Rank is 1-based by |x| descending among finite values.
  - `getUnitHistory({kind, layer, unit}): Promise<{values: (number|null)[]}>`, with one entry per token position and null for the unrecorded token.
  - `verifyAll(onProgress)`, `close()`.
- `close()` terminates the worker and rejects pending calls. The LRU budget is 256 MiB, counted as decoded `Float32Array` bytes.
- Errors cross the boundary as `NatlasError` (code, entry, details).

- [ ] **Step 1: Failing tests:**
  - `pool.test.ts`: for width 48, level 0 is 128×1 with cells 48–127 marked empty. Level 1 of a 4×4 grid takes the max-|x| element and keeps its sign. A non-finite element makes the pooled cell non-finite. Empty cells are ignored when pooling.
  - `cache.test.ts`: eviction keeps the total ≤ budget, in LRU order.
  - `rank.test.ts`: ties and non-finite values are excluded from `of`.
  - `provider.test.ts` (tiny fixture):
    - `getActivation` for (layer 0, pos 0, unit 28) returns `expected.json.stats_headline.layer0_max.value`, with rank 1;
    - the unrecorded last position returns `{notRecorded: true}`;
    - `getUnitHistory` has length 14 with a final null;
    - a tile request whose signal aborts rejects with an AbortError;
    - on the bad-checksum fixture, the first `getUnitTile` touching the damaged layer rejects with `code: "damaged"`;
    - after `close()`, calls reject.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement. Instantiate the worker with `new Worker(new URL("./worker.ts", import.meta.url), {type: "module"})`.
- [ ] **Step 4:** Run the full checks; all pass.
- [ ] **Step 5:** Commit: "Run archive access in a worker behind TraceProvider".

### Task 5: Atlas canvas (PixiJS)

**Files:**
- Create: `apps/web/src/atlas/layout.ts` (world geometry for both views; world↔cell picking), `apps/web/src/atlas/lod.ts` (level choice with hysteresis), `apps/web/src/atlas/AtlasCanvas.tsx` (Pixi Application + Viewport lifecycle), `apps/web/src/atlas/textures.ts` (texture LRU ≤ 128 MiB, destroy on evict and close; counts exposed to `window.__naDebug`), `apps/web/src/atlas/overlays.ts` (hover outline, selection outline, layer labels, hatched not-recorded overlay, minimap).
- Test: `apps/web/src/atlas/{layout,lod,textures}.test.ts`.

**Interfaces:**
- Consumes: `TraceProvider.getUnitTile` / `getOverviewTile` (Task 4), and `colour.ts` (Task 3) for the hatch and legend.
- Produces: `<AtlasCanvas provider view: "overview"|"units" position transform palette scaleMode dimTemplates selection onHover(cell|null) onSelect(cell|null) cameraCommand />`.
  - `Cell` is `{layer, unit}` in the units view and `{layer, position}` in the overview.
  - `cameraCommand` is `{type: "fit"|"zoomIn"|"zoomOut"|"focus", target?, nonce}`.
- Layout geometry, in world units with 1 unit = 1 cell:
  - Units view: layer `l` occupies rows `y0(l) = l*(rows+4)` … `+rows`, with a 24-cell left gutter for labels.
  - Overview: column = position and row = layer; each cell is 1 × 1 world unit, scaled to fit.
- Behaviour:
  - Render on demand (no loop while idle).
  - Hovering a transparent trailing cell yields `null`.
  - When the current position is unrecorded, the units view draws the hatched pattern over every layer, and hover reports `{notRecorded: true}`.
  - Camera moves animate over 250 ms, or instantly when `prefers-reduced-motion` is set.
  - On WebGL context loss, show the message "Graphics context lost — click to reload the view" and rebuild on click.

- [ ] **Step 1: Failing tests:**
  - `layout.test.ts`: for width 48, picking a world point in cells 0–47 of row 0 returns that unit, and cells 48–127 return null. For width 6912 (54 rows), unit 6911 sits at (127, 53). Layer gaps are not pickable. Overview picking maps (x, y) to (position, layer).
  - `lod.test.ts`: the projected-size thresholds follow the 3 px rule with ±20% hysteresis, so there is no flapping at the boundary.
  - `textures.test.ts`: with a fake texture factory, eviction calls `destroy()` and `destroyAll()` leaves a live count of 0.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement. Use `pixi.js` v8 `Application.init` (async), `pixi-viewport` with drag, pinch, wheel and decelerate, a `Texture` from `BufferImageSource`/`ImageSource` with `scaleMode: "nearest"`, and one `Sprite` per layer tile.
- [ ] **Step 4:** Run the full checks; all pass. Then run a manual dev check: `pnpm --filter web dev`, open the tiny fixture via a temporary dev hook if Task 7 isn't done, and capture a screenshot with Playwright into the scratchpad for the report.
- [ ] **Step 5:** Commit: "Render overview and neuron grids with PixiJS".

### Task 6: Workspace UI

**Files:**
- Create: `apps/web/src/workspace/store.ts` (Zustand: trace summary, view, position, selection, hover, transform, metric, scaleMode, dimTemplates, playing, speed, notice dismissed), `Workspace.tsx`, `TopBar.tsx`, `ModelNavigator.tsx`, `Inspector.tsx` (selected neuron: identity line `mlp.intermediate[i] · input to {module_path}`, value at token with sign and stored dtype, rank `r of N`, history bar chart (SVG, hatched null bar, "Go to peak"), Measurement panel: metric, scale, coverage `R of N tokens`, `Stored as {storage_dtype} (computed {compute_dtype})`, and "Bright means a large value, not an important one." linking to docs), `TokenTimeline.tsx` (groups "Reading your prompt" / "Generating", play/pause, step, speed, scrubber, position label `Token p / N-1`), `LegendChip.tsx`, `HoverCard.tsx`, `StatusBar.tsx` (verification state and recording size), `tokenText.ts` (display substitutions), `keyboard.ts`.
- Test: `apps/web/src/workspace/*.test.tsx` (testing-library + a fake TraceProvider built on the tiny fixture summary).

**Interfaces:**
- Consumes: `TraceProvider`, `AtlasCanvas` (`AtlasCanvas` is mocked in component tests).
- Produces: `<Workspace provider summary source />`, used by Task 7.
- Store actions: `setPosition`, `step(±1)`, `togglePlay`, `select`, `clearSelection`, `setTransform`, `setMetric`, `toggleCompareLayers`, `toggleView`.
- Playback advances at `speed` tokens/s, stops at the last token and is clamped to the token range.

- [ ] **Step 1: Failing tests:**
  - `tokenText.test.ts`: `" India"` → `"␣India"`, `"a\nb"` → `"a⏎b"`, `"\t"` → `"⇥"`, `"\u0007"` → `"·"`, and `"<script>alert(1)</script>"` renders as literal text, so `container.querySelector("script")` is null in every component that shows pieces.
  - `Workspace.test.tsx`: on mount, the selected position is the first generated token, and the notice shows once and stays dismissed after remount (localStorage). Space starts playback and advancing timers moves the position at 4/s. ←/→ step. Esc clears the selection. O toggles the view.
  - `Inspector.test.tsx`: at the unrecorded position it shows "Not recorded" and no numeric value. With a selection it shows the exact value from `getActivation`, formatted with sign, and `r of N`. The history has a hatched final bar.
  - `LegendChip.test.tsx`: the exact strings for the default and Compare-layers modes.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement. Match `docs/design/Workspace.dc.html` for the layout (left navigator 220 px, right inspector 300 px, bottom timeline, collapsible sidebars). Every interactive element needs an accessible name. The timeline tokens are buttons with `aria-pressed`.
- [ ] **Step 4:** Run the full checks; all pass.
- [ ] **Step 5:** Commit: "Add workspace: timeline, inspector, legend and playback".

### Task 7: Landing, gallery, import, export and errors

**Files:**
- Create: `apps/web/src/landing/Landing.tsx` (two entry points; "Run your own model" links to the docs page for the local lab, labelled "Coming in the next release" until M5), `Gallery.tsx` (cards: title, model, prompt excerpt, `MLP neurons`, token count, human size, `SYNTHETIC` badge, licence note), `OpenFile.tsx` (button + whole-page drag-and-drop; accepts `.natlas`), `apps/web/src/app/session.ts` (open from File or URL → provider → route `#/view`; holds the original Blob for export; closes the previous provider), `apps/web/src/app/ErrorScreen.tsx`, `apps/web/scripts/build-gallery.mjs`, `apps/web/public/examples/index.json`, `apps/web/public/examples/tiny-synthetic.natlas` (a copy of `examples/fixtures/tiny-valid.natlas`, kept equal by a test), and the dev middleware in `vite.config.ts`.
- Test: `apps/web/src/landing/*.test.tsx`, `apps/web/src/app/session.test.ts`, `apps/web/scripts/build-gallery.test.mjs` (run under vitest).

**Interfaces:**
- Produces: `openRecording(source: {file: File} | {url: string, name: string}): Promise<void>` and `exportRecording(): void` (it triggers a download via an object URL of the original Blob).
- `build-gallery.mjs [--captures ../../captures/gemma-3-1b-natlas]` reads each `.natlas` through the Task 2 reader (import the TS via `tsx`, or reimplement a minimal manifest read in the script; prefer importing). It writes `index.json` sorted with the synthetic fixture first, then the prompt-suite order from `python/prompts/gemma-suite.json`.

- [ ] **Step 1: Failing tests:**
  - `build-gallery.test.mjs`: running against a temp dir containing the tiny fixture yields one entry with `provenance: "synthetic"`, `tokens: 14`, and the correct `size_bytes`.
  - `session.test.ts`: opening a second recording calls `close()` on the first provider. The export Blob is byte-identical to the input (compare SHA-256). A version-2 fixture routes to the error screen with the exact version message, and the bad-path fixture routes to the "isn't a valid" message, with details in a disclosure.
  - `Gallery.test.tsx`: the synthetic card shows the `SYNTHETIC` badge, and real cards show the licence note.
  - `public/examples/tiny-synthetic.natlas` is byte-equal to `examples/fixtures/tiny-valid.natlas`.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement. Generate `index.json` from the real captures in `captures/gemma-3-1b-natlas` (git-ignored, so present locally) and commit the generated index; the `.natlas` files themselves are not committed.
- [ ] **Step 4:** Run the full checks; all pass.
- [ ] **Step 5:** Commit: "Add landing page, gallery, file import, export and error screens".

### Task 8: Offline docs section

**Files:**
- Create: `apps/web/src/docs/Docs.tsx` (left page list, rendered page, prev/next), `apps/web/src/docs/pages/*.md` (`how-it-works.md`, `reading-the-atlas.md`, `recordings.md`, `local-lab.md`, `shortcuts.md`, `glossary.md`, `format.md`), `apps/web/src/docs/pages.ts` (order + titles; imports with `?raw`), and `?` help links (component `HelpLink page anchor`) next to the legend chip, inspector headings and timeline.
- Test: `apps/web/src/docs/Docs.test.tsx`.

**Interfaces:**
- Content requirements (plain language first; technical detail in a "Technical detail" subsection on each page):
  - **how-it-works:** forward pass; prefill vs generation (the timeline step = one token position; the last emitted token is never fed back, which is why it is hatched); what an MLP neuron is here (the input to `down_proj`, `act(gate)·up`); bright ≠ important.
  - **reading-the-atlas:** the overview vs units views, LOD pooling (pooled cells show the largest |value|), the transforms and the default symlog with c = p50 and top = p99.9 and why (heavy tails: the max can be about 1,000× p99, see visualisation-findings), template tokens dimmed, the states (hatched, non-finite, empty), the inspector fields, and that index order carries no meaning.
  - **recordings:** what's inside a `.natlas`, verification, privacy (prompts are inside the file), synthetic labels, and the Gemma licence note.
  - **local-lab:** honest "coming in the next release" plus the CLI capture commands that work today (`neural-atlas capture …`, `validate`, `inspect`).
  - **shortcuts:** the Global Constraints key list.
  - **glossary:** activation, token, position, prefill, decode, MLP, RMS, percentile, symlog, layer/block.
  - **format:** a summary of the entry list, pointing to `packages/trace-schema`.
- Markdown is rendered with `react-markdown` and no `rehype-raw` (raw HTML stays escaped). Links to other pages use `#/docs/<page>`.

- [ ] **Step 1: Failing tests:** every page in `pages.ts` renders a heading; `#/docs/reading-the-atlas` shows "symlog"; a markdown string containing `<img src=x onerror=…>` renders no `img` element; and the legend chip's `?` link points to `#/docs/reading-the-atlas`.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Write the pages, keeping them accurate to the code and the findings doc, and wire the help links.
- [ ] **Step 4:** Run the full checks; all pass.
- [ ] **Step 5:** Commit: "Add offline docs section".

### Task 9: End-to-end, offline acceptance and performance smoke

**Files:**
- Create: `apps/web/playwright.config.ts` (it serves `vite preview` of the built app; Chromium only), `apps/web/e2e/viewer.spec.ts`, `apps/web/e2e/offline.spec.ts`, `apps/web/e2e/perf.spec.ts` (skipped unless `NA_PERF=1`), and `apps/web/src/app/debug.ts` (`window.__naDebug`: `textures()`, `workers()`, `lastHover()`; enabled only when `import.meta.env.MODE !== "production"` or `?debug=1`).
- Modify: the root `package.json` (`e2e` script), and `README.md` (how to run the viewer, how to regenerate the gallery, and the hosting note).

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Failing e2e tests:**
  - **viewer.spec:** open the synthetic gallery card; the canvas appears, the first generated token is selected and the notice is visible. Click timeline token 0, hover the canvas at layer 0 unit 28 (compute screen coordinates from `__naDebug` layout info), and the hover card shows the value equal to `expected.json…layer0_max.value` formatted to 4 significant figures. Select the last token: the hover card and inspector show "Not recorded". Press Space: the position advances. Click Export: the download's SHA-256 equals the fixture's. Open a second recording via the file input: `__naDebug.workers()` is 1 and `textures()` only counts the new recording's textures. Return to the landing page: both are 0.
  - **Corrupt files:** importing `tiny-bad-checksum.natlas` shows the damaged message naming the entry, and nothing is drawn (texture count 0). `tiny-bad-version.natlas` shows the version message. Random bytes renamed to `.natlas` show the "isn't a valid" message.
  - **offline.spec:** load the app, set `context.setOffline(true)`, import the fixture from disk, navigate (overview ↔ units, zoom, step); no request leaves the origin (Playwright `page.on("request")` records none, apart from blob: and data: URLs) and no errors appear in the console.
  - **perf.spec** (`NA_PERF=1`, local only): open `long-context.natlas` from the captures folder, then record the time to first drawn tile, the step latency for 20 steps and the worker cache peak. Print these values without asserting them, apart from first tile < 3000 ms.
- [ ] **Step 2:** Run the tests and confirm they fail. Run `pnpm exec playwright install chromium` first; downloads are pre-approved.
- [ ] **Step 3:** Fix whatever the e2e tests reveal.
- [ ] **Step 4:** Run the full checks + `pnpm --filter web e2e`, and `NA_PERF=1 pnpm --filter web e2e perf.spec` once, pasting the numbers into the report. All pass.
- [ ] **Step 5:** Commit: "Add end-to-end and offline acceptance tests".
