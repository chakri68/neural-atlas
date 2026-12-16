# Neural Atlas — Product & Engineering Specification

**Status:** Proposed v0.3 — UX defaults settled; research roadmap moved to `docs/research-roadmap.md`  
**Working name:** Neural Atlas  
**Platform:** Browser-based visualization + optional local Python inference engine  
**Primary stack:** React, TypeScript, PixiJS, pixi-viewport, PyTorch, Hugging Face Transformers

## 1. Vision

Neural Atlas is an interactive atlas of the internal activity of language models. Given a recorded inference run, it lets users navigate the model from a whole-network overview down to individual activation units, and replay how those activations changed as the model processed a prompt and generated an answer.

The experience should feel like a scientific imaging workstation crossed with Google Maps: a continuous, zoomable canvas, stable spatial coordinates, an activity timeline, and contextual inspection tools. It should be approachable for someone with no mechanistic interpretability background while retaining enough precision to be useful to researchers and developers.

The application visualizes measured computation, not a literal brain scan, consciousness, or a faithful explanation of the model's reasoning. An activation's magnitude is not proof of its causal importance.

### Product principles

- **Explore first:** a canvas, not a dashboard of unrelated charts.
- **One atlas, many runs:** navigation and inspection behave identically for imported and locally captured traces.
- **Frozen by default:** an inference trace is an immutable recording, not a live model or executable artifact.
- **Progressive disclosure:** reveal more information with zoom and selection rather than overwhelming users.
- **Scientific honesty:** identify the precise tensor, token position, measurement, normalization and capture limitations behind every view.
- **Local-first:** no account, remote inference service or upload to a server required.

## 2. Two operating modes

| Capability | Snapshot viewer | Local model lab |
|---|---|---|
| Open built-in examples | Yes | Yes |
| Import existing trace files | Yes | Yes |
| Download/export a recording | Yes | Yes |
| Pan, zoom, inspect and replay | Yes | Yes |
| Compare compatible recordings | Yes | Yes |
| Load a model and enter new prompts | No | Yes |
| Execute model inference | Never | On user's machine |
| Python/PyTorch installation | Not required | Required |
| Network required | Not for local imports after app is available | Not for cached models and local app |

### 2.1 Snapshot viewer

A static web application that can be hosted on GitHub Pages or any static hosting service. The user can open curated example runs or drag a `.natlas` file into the browser. The term upload refers to importing a local file into the browser; the file is not transmitted to a backend.

The uploaded artifact contains precomputed activations, token records, model topology, statistics and visualization tiles. No model weights, Python runtime, inference endpoint, browser LLM, or tensor recomputation is necessary. Pan/zoom, playback, color mapping and basic inspection are ordinary rendering/data-reading operations; they do not execute the original network. Optional comparison arithmetic on recorded values is not model inference.

Examples may be bundled with the site or fetched as immutable static assets on demand. Real recordings must identify their provenance. Synthetic examples must be conspicuously labeled.

A snapshot cannot answer a different prompt, regenerate a response, reconstruct missing tensors, or change the model. It is a scientific recording of one run. A user wanting a new trace can switch to Local Model Lab or import another file.

### 2.2 Local model lab

The same frontend, served locally by a Python service bound to loopback. Users select a supported Hugging Face checkpoint or local model directory, choose a capture profile, enter a prompt and start inference.

The local runtime records activations with PyTorch instrumentation, streams token text and capture progress to the UI, writes data incrementally, and finalizes an immutable `.natlas` recording. The result opens in the same viewer as any uploaded snapshot.

Live visualization during capture is optional after MVP; initially the atlas becomes available after finalization. Streaming text is not a requirement for the snapshot viewer. Model downloading is an explicit local user action. Existing model caches should be reused.

## 3. Primary user experience

### Landing

Two equal entry points: **Explore a recording** and **Run your own model**. An example gallery makes the product useful without installing anything. Examples show model, prompt excerpt, captured tensor types, token count and file size. Local mode shows a setup guide when the local runtime is unavailable.

**First open of a recording:** camera fit to the whole model, first generated token selected, default metric shown (see §6). Never start on an empty canvas. A one-line dismissible notice appears on first use: *"Shows recorded activations, not explanations or causes."* Further caveats live in the inspector, not in pop-ups.

### Docs section

A built-in, offline **Docs** area (top-bar *Help* and landing-page link), shipped with the static bundle so it works without a network. Plain-language first, with technical detail one click deeper:

- **How it works:** what a language model forward pass is, prefill vs generation, what an activation and an MLP neuron are, and why bright ≠ important.
- **Reading the atlas:** zoom levels, the timeline, colour scales and legend chip, missing/not-recorded states, the inspector fields.
- **Recordings:** what is inside a `.natlas` file, privacy, provenance and synthetic-example labels.
- **Local model lab:** install, supported models, capture profiles, storage estimates.
- **Reference:** keyboard shortcuts, glossary, `.natlas` format and adapter guides (rendered from `docs/`).

UI elements link to the relevant section (a small `?` next to the legend, inspector and timeline).

### Workspace layout

```text
┌───────────────────────────────────────────────────────────────────┐
│ Neural Atlas  /  Recording name    Open  Compare  Export    Help  │
├──────────────┬─────────────────────────────────┬──────────────────┤
│ Model tree   │                                 │ Inspector        │
│              │       Infinite PixiJS canvas   │ Layer / tensor   │
│ Embedding    │                                 │ Unit / token     │
│ Block 00     │       Activity atlas            │ Signed value     │
│ Block 01     │                                 │ Rank / baseline  │
│ ...          │                       Minimap   │ Activity history │
├──────────────┴─────────────────────────────────┴──────────────────┤
│ Prompt tokens  |  Generated tokens   ◀  ▶  Step  Speed  Scrubber  │
└───────────────────────────────────────────────────────────────────┘
```

The canvas is the dominant surface. Sidebars collapse independently. Controls float above the canvas when practical. Keyboard shortcuts: space play/pause, left/right previous/next timeline step (token), +/- zoom, F fit to content, Esc clear selection. Provide accessible DOM equivalents for selection, timeline and tensor inspector.

### Visual language

Dark neutral background, subtle grid, restrained heatmap colors, readable monospace values and compact controls. Use a perceptually ordered sequential palette for absolute activity and a diverging palette centered at zero for signed values or signed differences. Default palettes are colorblind-safe (e.g. viridis-style sequential, blue–orange diverging); always show numeric values and never rely on hue alone. Missing/uncaptured values render as a hatched grey pattern with the tooltip "Not recorded"; invalid (non-finite) values use a distinct marked state. Neither is ever drawn as zero.

**Labels:** plain language first, technical identifier underneath — e.g. "MLP neurons" / `mlp.intermediate`, "Residual stream" / `residual.block_output`, "Reading your prompt" / prefill, "Generating" / decode.

**Hover card:** layer, unit index, recorded value at the current token, and the unit's rank within that layer at that token. No "unusually active" or semantic wording without a defined baseline (§6).

Use smooth camera transitions and crossfade between levels of detail. Respect reduced-motion settings. No decorative animated neurons or fabricated connections in real recordings.

## 4. Semantic zoom and atlas geometry

A deterministic layout assigns each layer, component and feature index stable world coordinates for a given architecture and layout version. The same position identifies the same captured unit across compatible runs. A neuron tile is an indexed coordinate, not a claim that the model has biological spatial anatomy.

| Zoom level | Content | Interaction |
|---|---|---|
| L0: Overview (default) | Layer × token grid: one row per layer, one column per token position, cell = RMS of that layer's tensor at that token | Select layer or token, fit, navigate minimap |
| L1: Block | Attention, MLP and residual stream regions, where captured | Expand component, switch tensor type |
| L2: Feature groups | Contiguous index ranges, multi-resolution heatmap tiles | Inspect range statistics, zoom further |
| L3: Individual units | One cell per captured activation feature | Hover exact recorded value, select/pin unit |
| L4: Unit detail | Inspector chart across recorded token positions | Navigate to peak, export history |

Default layout: a vertical stack of transformer layers with aligned component columns. Inside a component region, units are packed in a deterministic row-major grid. **Layout version 1:** grids are 128 columns wide; rows = ceil(width / 128); unit `i` sits at column `i % 128`, row `floor(i / 128)`. Layers with different widths differ only in row count; trailing cells of the last row are empty, not missing data. Never reorder by activation on the main atlas. A separate ranked list and a per-layer value histogram sit beside the grid.

**Index order carries no meaning.** Neurons within a layer can be permuted without changing the model, so spatial "regions" in an index-ordered grid are coincidence; the UI must not suggest otherwise. Real structure lives across layers, across tokens and in a few outlier channels — which is why L0 is the layer × token overview. A later layout version may use a fixed, per-checkpoint order derived from activation profiles over many prompts (never re-sorted per run); that is post-v1 research.

Attention is a separate query/key matrix view with head selector, causal masking and token labels. Show only captured attention probabilities, not invented links between arbitrary neurons. Residual stream dimensions must be labeled as features/channels rather than MLP neurons. Normalization, embedding and output-head views may be added later.

The canvas can show whole-prompt summaries and token-specific activity. At any zoom, the inspector identifies aggregation (e.g. max absolute value, mean absolute value or RMS), captured coverage, scale and units.

## 5. Timeline and inference semantics

An autoregressive model first processes a prompt (prefill), then predicts tokens one at a time (decode). The activations at a token position predict the following token; they do not describe the newly emitted token as an input until that token is processed in a later forward pass.

Record both sequence position and generation event explicitly:

- `token_position`: zero-based position in the actual tokenized model input, including template/special tokens.
- `forward_event_id`: which model forward produced the observation.
- `phase`: `prefill` or `decode`.
- `query_positions`: actual positions processed during the forward event.
- `predicted_token_position`: position of the next sampled token, if any.
- `emitted_token_id`: the sampled next token, if any.

Example: prompt tokens P0–P2 are processed during prefill; the representation at P2 predicts G0. The next decode event processes G0 and predicts G1. The last emitted token may have no captured input activation unless an explicitly labeled extra forward is run. Do not fabricate it.

**Timeline step = one token position.** Every UI step, tile key and playback tick refers to a single query position: prompt positions 0…N-1 (all produced by the one prefill event), then one step per decode event. The `forward_event_id` and phase are shown in the inspector, not on the scrubber. A step is labeled with the input token at that position and, where applicable, the token it predicted.

Timeline views:

1. **Token (default):** activations when that input token was processed, with the predicted next token shown alongside.
2. **Prompt overview:** aggregate across captured prompt positions; the aggregation is always named in the legend.

Replay is playback of stored steps, not regeneration. Default speed 4 tokens/s, adjustable; allow scrubbing, play/pause, step and jump to selected token. Preserve raw token IDs and tokenizer pieces; present decoded text safely, including whitespace and special tokens. Display missing records as unavailable. Store exact tokenized chat template inputs when permitted.

## 6. Measurements and scientific integrity

### MVP captured tensors

| Tensor kind | Canonical per-position shape | Meaning |
|---|---|---|
| `mlp.intermediate` | `[intermediate_width]` | Actual vector entering MLP down projection, after activation/gating when applicable |
| `residual.block_output` | `[hidden_width]` | Decoder block output at a declared hook location |
| `logits.top_k` | `[k]` values and token IDs | Highest next-token scores at generation query positions |
| `attention.probs` (optional) | `[heads, query_positions, key_positions]` | Attention weights, only when the backend exposes them |

The MVP prioritizes MLP intermediate activations. Residual outputs are optional by capture profile. Capture metadata must include exact module path, hook location, tensor semantics, dimensions, dtype, backend and transformations. In gated architectures, the vector entering `down_proj` is generally the elementwise product of an activated gate and up-projection; it is not equivalent to either projection alone.

Activity metrics: raw signed value, absolute magnitude, RMS, mean absolute magnitude, maximum absolute magnitude and coverage. **Default metric:** absolute magnitude at the current token; others are in a single dropdown, and switching to signed value switches to the diverging palette.

**Default scale:** per layer, fixed for the whole run, from percentiles of the finite absolute values of that layer's tensor across the captured content positions; chat-template/special-token positions are excluded from these statistics (precomputed in `stats.json`). The linear transform scales to p99; the default symmetric-log transform uses p50 and p99.9 (see below). This keeps early layers visible while preserving comparison across tokens. A single **"Compare layers"** toggle switches to one shared scale across all layers of that tensor kind; manual override is available in the inspector. A persistent legend chip states the active scale, e.g. *"Scale: per layer · symlog c = p50 0.030, top = p99.9 1.18"*. Per-frame normalization is not offered in v1.

**Colour transform:** activations are heavy-tailed, so a linear map leaves most cells black. The renderer supports three transforms applied in the colour shader: linear, symmetric log (`sign(x)·log1p(|x|/c)`, with `c` from per-layer stats) and percentile (colour by rank within the layer). **Default: symmetric log** with `c` = the layer's p50 and the ceiling at the layer's p99.9 (values above it saturate), both over content positions; chosen from Gemma 3 1B captures, see [visualisation-findings.md](visualisation-findings.md). In the L0 overview, chat-template and special-token columns are dimmed by default (toggle to restore) and left out of the row scale. The legend names the active transform; the inspector always shows the raw value. Across runs use a common scale or explicitly report incomparable scales.

Keep signed raw data in FP32 or FP16 according to capture profile; distinguish stored precision from original compute dtype. Quantization, sampling or clipping must be documented. Display percentile ranks only against a defined population. If no baseline exists, do not describe a unit as unusually active or semantically meaningful.

No neuron names such as “mathematics neuron” without an external, explicitly attributed annotation/evaluation. No causal conclusions from heatmaps or attention. Causal interventions, sparse autoencoders and feature attribution are future research functionality.

## 7. Architecture

```mermaid
flowchart LR
    A[Bundled examples] --> R[Snapshot reader]
    B[Local .natlas import] --> R
    C[Local PyTorch runner] --> D[Architecture adapter and hooks]
    D --> E[Trace writer and tile builder]
    E --> F[Immutable .natlas]
    F --> R
    R --> G[Shared trace provider]
    G --> H[PixiJS atlas renderer]
    G --> I[React timeline and inspector]
```

### Frontend

- React + TypeScript + Vite for workspace and application shell.
- PixiJS v8 for GPU-accelerated rendering; compatible pixi-viewport for camera controls.
- Zustand or equivalent lightweight store for view state and selection; keep bulk tensor arrays and GPU textures outside reactive state.
- Web Workers for file validation, archive indexing, binary decoding and optional comparison arithmetic.
- IndexedDB/OPFS only for opt-in local persistence or large-file caching; browser file selection is enough for MVP.
- Static build must have no dependency on Python endpoints for viewer mode.

### Local runtime

- Python, PyTorch, Transformers, NumPy and safetensors.
- FastAPI for local setup, job control, event streaming and serving the same frontend bundle.
- One model worker per active job in MVP; cancellation, errors and resource limits are explicit.
- Architecture adapters declare supported checkpoints, tensor locations and capabilities. No universal arbitrary-model promise.

### Separation of concerns

The inference runtime does not own visualization geometry. The renderer does not know how PyTorch works. The portable recording format is the boundary. Future LiteRT-LM or other runtime adapters may emit the same format if they can capture equivalent tensors. Unavailable tensors remain unavailable.

## 8. Portable snapshot format (`.natlas`)

Versioned, immutable ZIP64-compatible archive; use ZIP STORE for large binary entries so the reader can index and range-read without inflating the entire archive. Small JSON entries may be stored uncompressed in v1 for simplicity. File-backed readers use Blob.slice; hosted examples may use HTTP Range with a bounded full-download fallback. Never assume every host supports range requests.

```text
recording.natlas
  manifest.json
  model.json
  tokens.json
  events.json
  tensors/index.json
  tensors/mlp/layer_000/chunk_000.safetensors
  tensors/residual/layer_000/chunk_000.safetensors
  tiles/index.json
  tiles/mlp/layer_000/position_000/level_01.bin
  tiles/mlp/layer_000/prompt/level_01.bin
  stats.json
  checksums.json
```

### Manifest (illustrative; superseded by `packages/trace-schema`)

The JSON Schemas in [`packages/trace-schema`](../packages/trace-schema) are normative for format v1. The example below is illustrative only and may differ from them.

```json
{
  "schema_version": "1.0.0",
  "trace_id": "uuid",
  "status": "complete",
  "provenance": "recorded",
  "created_at": "2026-12-15T12:00:00Z",
  "model": {
    "architecture": "llama",
    "checkpoint": "local-or-hf-identifier",
    "revision": "resolved-revision-or-null",
    "weight_fingerprint": null,
    "tokenizer_fingerprint": null,
    "num_layers": 16,
    "hidden_size": 2048,
    "intermediate_size": 8192
  },
  "runtime": {
    "name": "pytorch",
    "torch_version": "recorded-version",
    "transformers_version": "recorded-version",
    "device": "cpu",
    "compute_dtype": "float32",
    "attention_backend": "recorded-backend"
  },
  "capture": {
    "profile": "standard",
    "tensor_kinds": ["mlp.intermediate", "residual.block_output"],
    "storage_dtype": "float16",
    "batch_size": 1,
    "use_cache": true
  },
  "layout_version": "1",
  "files": {
    "model": "model.json",
    "tokens": "tokens.json",
    "events": "events.json",
    "tensors": "tensors/index.json",
    "tiles": "tiles/index.json",
    "stats": "stats.json",
    "checksums": "checksums.json"
  }
}
```

`status` is one of `complete`, `partial` or `cancelled`; only `complete` traces may omit coverage warnings in the UI. `model.json` lists layers/components and tensor dimensions, including per-layer overrides. `tokens.json` lists ordered positions, token IDs, token pieces, role/phase and optional decoded spans. `events.json` describes forward events, sampled outputs, elapsed times and coverage. `tensors/index.json` maps tensor kind, layer, position/event ranges, chunk entry, tensor key, shape, dtype and exact hook semantics. Attention chunks use explicit query/key ranges rather than forcing ragged matrices into a fixed sequence square. `tiles/index.json` maps tensor kind, layer, position (or `prompt` aggregate), level, metric and tile coordinate to binary offsets and aggregation metadata. `stats.json` contains, per tensor kind and layer: percentiles of finite absolute values (p1, p5, p25, p50, p75, p95, p99, p99.9, max) over all positions, and a second set at the same levels over content positions only (chat-template/special-token positions, identified by role in `tokens.json`, excluded; the excluded positions are listed), which sets the default scale (linear: p99; symmetric log: `c` = p50, ceiling p99.9); the token position and unit index of the layer max; a log-binned histogram of absolute values over all positions (64 bins); RMS per token position (feeds the L0 overview); plus the shared cross-layer scale, i.e. the content-position percentiles pooled over all layers of that tensor kind (see [visualisation-findings.md](visualisation-findings.md)). This lets any colour transform be applied without touching the model. Checksums use SHA-256 for archive entries other than the checksum document itself; they detect corruption, not publisher authenticity. **Verification rule:** an entry (raw chunk or tile pack) is fully hashed the first time any part of it is read, and its data is shown only after it verifies; tile packs and raw chunks should therefore stay small (target 1–4 MiB). No per-block hashes in v1.

Raw tensor chunks use safetensors, never pickle or executable Python serialization. Browser reader implements bounded safetensors header parsing and typed-array access; it must validate shapes, byte offsets, endianness and dtype. Use a shared JSON Schema for metadata and cross-language fixture tests.

### Tile format

**Ruling (M3):** Tiles are optional in format v1. When `tiles/index.json` is absent, the viewer derives coarser levels by max-|x| pooling of stored raw chunks in a Web Worker. This is display aggregation of recorded values, not model computation.

Precompute a pyramid using 2x2 aggregation over deterministic feature grids. **The finest level is not stored as tiles:** full-resolution views and hover values read directly from the raw safetensors chunks, so the pixels and the inspector always show the same numbers. Pyramid tiles cover only the coarser levels (level 1 and up). Store numeric tile values (e.g. FP16 max absolute magnitude, FP32 sum of squares and valid count where needed), not merely screenshots. Provide tile dimensions, metric, coverage and position index. Preserve signed raw chunks for exact stored-value inspection. Low-resolution aggregation must not silently erase missingness. Use lazy tile loading and binary packing; the logical path example above need not imply one ZIP entry per tiny tile in production. Group tiles into indexed packs to limit archive overhead.

No inference or tensor pyramid construction is required in snapshot mode. Color changes use stored values; replay switches stored per-position tiles. If a snapshot lacks a requested precomputed metric, disable that metric rather than computing a missing model measurement.

### Reader API (TypeScript)

```ts
interface TileKey {
  kind: TensorKind;            // e.g. "mlp.intermediate"
  layer: number;
  position: number | "prompt"; // token position, or prompt aggregate
  level: number;               // >= 1; level 0 reads raw chunks
  metric: TileMetric;          // e.g. "max_abs", "rms"
  tile: { x: number; y: number };
}

interface TraceProvider {
  getManifest(): Promise<TraceManifest>;
  getTopology(): Promise<ModelTopology>;
  getTokens(): Promise<TokenRecord[]>;
  getEvents(): Promise<ForwardEvent[]>;
  getStats(): Promise<TraceStats>;         // scales and summaries
  getCoverage(): Promise<TraceCoverage>;   // what was captured / which metrics exist
  getTile(key: TileKey, signal?: AbortSignal): Promise<ActivityTile>;
  getActivation(key: ActivationKey): Promise<RecordedValue | null>;
  getUnitHistory(key: UnitKey): Promise<UnitHistory>;
  close(): Promise<void>;
}
```

Implement `ArchiveTraceProvider` and optional `StaticAssetTraceProvider`; local finalized traces use the same archive provider or local range-backed reader. The provider owns validation, caching and missing-data reporting; the UI uses `getCoverage()` to grey out unavailable tensors and metrics rather than erroring. The renderer only requests visible data. Reject incompatible major schema versions with actionable messages.

## 9. PyTorch capture engine

### Initial compatibility

Support decoder-only, dense, text-only Hugging Face causal language models with explicitly tested adapters. Start with a small Llama-family checkpoint (roughly 0.5–1B parameters where available); add Qwen-family models once the first adapter passes. CPU must be supported; CUDA and MPS are optional based on available hardware and dtype support. Do not promise support for arbitrary `nn.Module`, mixture-of-experts, multimodal, quantized/fused or custom remote-code models in MVP.

Use `AutoModelForCausalLM`, `AutoTokenizer`, `model.eval()`, and `torch.inference_mode()`. Load safetensors-backed checkpoints and disable remote custom code by default. Prefer an explicit single-sequence decoding loop to make prefill/decode boundaries, KV cache use, sampling and capture alignment auditable. Use the model's supported cache and position APIs; test against standard Transformers generation on a pinned version. Greedy sampling first; seeded temperature/top-p later. Record sampling configuration, stop condition and runtime versions.

### Adapter contract

```python
class ModelAdapter(Protocol):
    def supports(self, config) -> bool: ...
    def describe_topology(self, model) -> dict: ...
    def capture_points(self, model, profile) -> list[CapturePoint]: ...
    def prepare_prefill(self, token_ids): ...
    def prepare_decode(self, token_id, cache, position): ...
    def extract_output(self, model_output): ...
```

For a supported Llama-style MLP, instrument the input to each `mlp.down_proj` via `register_forward_pre_hook`. Instrument decoder block outputs with `register_forward_hook` and adapter-specific output extraction. Validate that the captured tensor has the expected rank and width. Register pre-hooks with `with_kwargs=True` (or assert positional calling) so a keyword-argument call cannot yield an empty `args`. Decoder-layer return types (tuple vs tensor) vary across Transformers versions; adapters pin a tested version and extract outputs explicitly. Capture the actual forward values, not a second independently reconstructed approximation of the MLP. Do not mutate the input/output or return replacement values from observation hooks.

Illustrative hook (adapter must resolve actual modules and event context):

```python
def mlp_pre_hook(layer_index, writer, context):
    def hook(module, args, kwargs):  # registered with with_kwargs=True
        x = (args[0] if args else kwargs["input"]).detach()  # [batch, query_positions, intermediate_width]
        context.validate_shape(x, layer_index)
        writer.append(
            kind="mlp.intermediate",
            layer=layer_index,
            event=context.current_event,
            positions=context.query_positions,
            values=x[0].to(device="cpu", dtype=context.storage_dtype).contiguous(),
        )
    return hook
```

This is illustrative, not a tested implementation. The synchronous CPU copy is simple but can stall GPU execution; improve transfer pipelining only after profiling. Writers must own the copied storage before model buffers are reused. Bound pending data and apply backpressure rather than silently dropping activations. Remove hooks in `finally` on success, error or cancellation. No autograd graph retention. Use chunked disk writes and online summaries; finalize visualization tiles from recorded chunks. Keep memory bounded by chunk sizes rather than whole-run tensors.

### Inference sequence

1. Resolve local model, adapter and tokenizer; check hardware, disk space and configured limits.
2. Apply chat template when appropriate, tokenize, resolve capture positions and estimate trace size.
3. Install observation hooks and initialize temporary trace directory.
4. Prefill prompt; capture activations for each configured position. Record next-token top-k logits and sampled token.
5. Decode with cached prior state; record one forward event per new query position. Stop at EOS, token budget or cancellation.
6. Remove hooks, finalize metadata/statistics/tiles, validate archive and atomically publish `.natlas`.
7. Open recording in the shared viewer. On failure, delete temporary data or explicitly export a validated partial snapshot; never mark a partial trace complete.

Attention capture may require a supported eager attention implementation and can increase compute and memory substantially. Record the chosen backend; do not silently switch or claim that eager and fused runs are identical. Disable attention when unsupported. Default to no attention capture and no full logits capture.

### Capture profiles

| Profile | Captured content | Intended use |
|---|---|---|
| Compact | MLP activations on selected positions/layers, basic summaries | Low RAM or exploratory use |
| Standard | All MLP positions/layers, FP16 storage, top-10 logits | Default full atlas |
| Detailed | MLP, residual streams, optional attention, FP32 storage | Deeper analysis |

Expose explicit layer/position ranges, maximum prompt/generated tokens and max disk budget. Defaults: Standard profile, greedy decoding, 64 new tokens (maximum 128), 256 prompt tokens, no attention capture — chosen so a first run is quick. Compact never implies unavailable values can be recovered. FP16 storage is an approximation of FP32 values and must be marked as such. If attention is enabled, estimate storage separately using actual query/key lengths.

## 10. Local service and CLI

Proposed endpoints, all under `/api/v1`:

| Method / path | Purpose |
|---|---|
| GET `/health` | Runtime and API compatibility |
| GET `/capabilities` | Device availability, adapters, supported capture profiles |
| GET `/models` | Configured local models and cached identifiers |
| POST `/models/prepare` | Explicit model loading/download job |
| POST `/runs/estimate` | Token counts and estimated capture size |
| POST `/runs` | Start one capture job |
| GET `/runs/{id}` | Job state and progress |
| GET `/runs/{id}/events` | SSE: token, phase, progress, warning, error, completion |
| POST `/runs/{id}/cancel` | Cancel safely |
| GET `/runs/{id}/snapshot` | Download or range-read finalized archive |

Job states: `queued`, `loading`, `prefill`, `decoding`, `finalizing`, `complete`, `cancelled`, `failed`. Events carry sequence numbers to support reconnect and avoid duplicate tokens. The service returns structured errors and never exposes arbitrary filesystem paths. Use a local session token, validate request Origin/Host, disable permissive CORS, and serve UI and API from the same loopback origin. The public hosted viewer should link to instructions for local mode, not probe localhost by default.

Proposed CLI:

```sh
# Start the local workspace
neural-atlas serve --host 127.0.0.1 --port 8765

# Capture without a UI (supported model path or checkpoint)
neural-atlas capture --model ./models/my-model \
  --prompt "What is the capital of India?" \
  --profile standard --max-new-tokens 64 \
  --out ./traces/capital.natlas

# Validate or inspect an archive without loading a model
neural-atlas validate ./traces/capital.natlas
neural-atlas inspect ./traces/capital.natlas
```

These commands define the intended interface, not an already published package.

## 11. PixiJS rendering engine

- Maintain one PixiJS application with a viewport camera. Keep world coordinates independent of device pixel ratio and browser size.
- Use a deterministic layout engine that generates bounds for layers/components and tile grids. A spatial index or regular-grid math identifies visible tiles and hit-test targets.
- On zoom changes choose level of detail from projected cell size with hysteresis, then request only visible tiles. Crossfade when replacement tiles are ready; cancel obsolete requests.
- Use texture-backed tiles or batched meshes rather than creating a Pixi object per neuron. At high zoom, render cell borders, selection outlines and labels only for visible cells.
- Convert pointer coordinates to world coordinates, resolve the layer/component/feature index, and fetch its stored signed value for the active position. Keep hover inspection responsive without reading an entire layer repeatedly.
- Use a GPU color lookup texture or shader where practical, so normalization/palette changes do not require rebuilding geometry. Support WebGL as baseline, with optional WebGPU after testing.
- Keep separate layers for heatmaps, structural labels, hover and selection overlays; draw the minimap from low-resolution tiles.
- Use LRU limits for decoded chunks and GPU textures; destroy textures on eviction, release workers and file handles on trace close, and recover from graphics context loss.
- Render on demand while paused; use a frame loop only for transitions, interaction or playback. Cap resolution on weaker devices.

### Suggested component tree

```text
App
  Landing / LocalSetup / ExampleGallery / Docs
  Workspace
    TopBar
    ModelNavigator
    AtlasCanvas (PixiJS)
      Camera / Layout / TileManager / HeatmapRenderer / Overlays
    Inspector
    TokenTimeline
    StatusBar
```

Shared UI state: active trace, active event/position, tensor kind, selection, camera, metric, scale, palette, playback and optional comparison trace. Do not put millions of values in React state or JSON network responses.

## 12. Comparison mode (post-core MVP)

Side-by-side atlases with a synchronized camera; difference mode shows B minus A on a common diverging scale. Positions are aligned explicitly by the user, never by text matching alone. Exact difference requires matching checkpoint fingerprint, tokenizer, tensor semantics and dimensions; otherwise only side-by-side viewing is allowed, with the reason shown. Cross-model comparison is visual only, never neuron-to-neuron. Detailed design is deferred until after v1.

## 13. Performance and resource budgets

For 24 layers, intermediate width 8,192, and 200 captured positions, raw FP16 MLP storage is 24 × 8,192 × 200 × 2 = 78,643,200 bytes (75 MiB). This excludes model weights, KV cache, residuals, attention, archive metadata and tiles. Because the finest level is read from raw chunks (§8), the 2x2 pyramid adds roughly one-third of the base grid's element count per stored metric (¼ + ¹⁄₁₆ + … ≈ ⅓) at the same dtype; each extra metric and padding add overhead. Attention storage may grow quadratically in sequence length across a full run.

The estimator must use actual per-layer widths, selected positions, dtype, attention head count/query/key ranges and chosen tile metrics. Warn when the job may exceed memory or disk limits. A 16 GB RAM machine should be able to explore recorded traces without loading weights; local inference depends on checkpoint, dtype and device. No blanket performance promise for large models.

Initial engineering targets (to be benchmarked, not guaranteed):

- Smooth camera interaction at 60 FPS target / 30 FPS acceptable on reference desktop with a 100 MiB trace.
- First usable atlas within 3 seconds after opening a local 100 MiB validated trace, with full checksum verification streamed or clearly pending.
- Under 256 MiB decoded CPU tile/chunk cache and 128 MiB GPU texture cache by default; adjustable for devices.
- Token/event changes should display a coarse view quickly while detailed tiles load asynchronously.
- No main-thread archive parsing or whole-trace JSON materialization.

Benchmark with real small-model recordings and synthetic larger fixtures; label synthetic data. Measure startup, time to first visible tile, event switch latency, frame times, peak memory, capture throughput and archive size. Publish reference hardware and configurations.

## 14. Privacy, security and robustness

- Imported traces can contain sensitive prompts, responses, tokens and internal activations; display a privacy notice before export/share. No telemetry or remote uploads by default.
- Do not execute archive content, arbitrary code, scripts or custom model repositories. Render text as text, not HTML. Treat snapshot metadata as untrusted.
- Enforce bounded manifest/header size, entry count, declared and actual uncompressed bytes, tensor dimensions, offset arithmetic, valid paths, supported dtypes and archive limits. Reject duplicate paths, traversal, absolute paths, encrypted archives and unsupported compression. Never extract arbitrary paths to disk.
- Verify ZIP metadata/CRC and SHA-256 checksums; validate index references and actual tensor byte lengths. Checksums do not prove trust. Load visible data progressively, visibly mark pending verification, reject corrupt chunks and stop rendering corrupt archives.
- Apply browser CSP and avoid external resources in imported metadata. No fetching model URLs embedded in traces.
- Local model downloads only after explicit consent; resolve and pin revisions. Prefer safetensors, disable custom remote code by default, and use supported built-in adapters. Restrict local model and output paths to explicitly authorized roots; bind only to loopback by default.
- Partial/cancelled captures have explicit status and coverage; missing values are never imputed. Handle out-of-memory, unsupported models, disk exhaustion, file incompatibility and browser graphics failure with actionable messages.
- Exporting a trace can optionally redact displayed prompt/response strings, but token IDs and activations may still reveal information. Do not present redaction as anonymization.

## 15. Repository structure

```text
neural-atlas/
  apps/
    web/                     # React/Vite, shared viewer and lab UI
      src/
        atlas/               # layout, camera, tiles, rendering, picking
        trace/               # providers, worker, validation, caching
        workspace/           # timeline, inspector, navigation
        lab/                 # model setup and capture workflow
  packages/
    trace-schema/            # JSON Schema, TS types, format spec, fixtures
  python/
    neural_atlas/
      adapters/              # architecture-specific instrumentation
      capture/               # generation loop, hooks, resource limits
      trace/                 # chunk writer, statistics, tiles, archive
      server/                # FastAPI, jobs, SSE, static UI serving
      cli.py
    tests/
  examples/                  # small immutable .natlas fixtures + provenance
  docs/
    spec.md                  # this document
    research-roadmap.md      # Phases 5–6 (moved from spec §19)
    ui-theme.md              # visual style reference
    trace-format.md
    capture-adapters.md
  README.md
```

Use a TypeScript workspace and Python `pyproject.toml`. Pin compatible dependencies, test Python and TypeScript readers against shared golden fixtures and document model/license requirements. The exact project/package name and licensing of the code remain open decisions.

## 16. Implementation phases and acceptance criteria

### Phase 0 — Trace proof of concept

- Implement one supported small-model adapter and capture one real inference run on CPU.
- Verify the MLP hook values against direct module observation in a small reference model; verify prefill and decode position mapping, including final emitted token.
- Export the first trace fixture and round-trip raw values through Python and TypeScript readers within declared storage precision.
- Validate that model output with observation hooks matches uninstrumented greedy output for a fixed model/backend under the same settings.
- Visualisation check: capture 5–10 varied prompts, plot per-layer value distributions and per-token RMS, and compare linear, symmetric-log and percentile colouring side by side; record the chosen default and its reasoning in `docs/`.

### Phase 1 — Static snapshot viewer (first public deliverable)

- Example gallery, local file import, manifest validation and errors.
- PixiJS canvas with deterministic layers, heatmap tiles, pan, continuous zoom and semantic LOD.
- Token timeline, replay, neuron picking and exact stored-value/history inspector.
- Export original snapshot bytes unchanged; no Python dependency or model inference.
- Acceptance: after static app assets are cached/available, open a local snapshot with network disabled; navigate all supported levels and replay without inference or backend requests. Imported snapshot remains byte-identical. Test missing and corrupt data states.

### Phase 2 — Local model lab

- Local Python service, CLI, model selection, resource estimate, prompt form and capture profiles.
- Job progress, token text, cancel/error handling and atomic archive finalization.
- Acceptance: load a supported local checkpoint, generate a response, save trace and open the same file in the standalone hosted viewer without installing PyTorch there. Both viewers show matching values and layout.

### Phase 3 — Advanced exploration

- Compatible trace comparison and aligned playback.
- Attention matrix and residual stream views where captured.
- Unit bookmarks, exportable histories, baseline statistics and annotation support.
- Acceptance: comparing a trace with itself (or a byte-identical copy) produces zero differences at every position; separately captured runs may differ by nondeterminism and are not required to; incompatible identities disable exact difference mode; attention labels match captured query/key positions.

### Phase 4 — Research extensions (optional)

Additional architecture adapters, LiteRT-LM import if exact intermediate buffers are accessible, live capture tiles, activation interventions, sparse autoencoder features and batch experiments. Each must document the changed inference conditions and measured limitations.

### Phases 5–6 — Research (optional)

Functional localization, human brain alignment and a comparative cognitive atlas overlay. Methods, evidence requirements and acceptance criteria: [`research-roadmap.md`](research-roadmap.md).

### Testing strategy

- Python unit tests: hook lifecycle, adapter validation, position/event alignment, cancellation, storage budgets, metrics, nonfinite values and archive round trip.
- TypeScript unit tests: schemas, archive bounds, endian/dtype conversion, tile indexing, world-to-unit mapping, normalization and comparison rules.
- End-to-end tests: open fixtures, select tokens, zoom, inspect exact values, replay, corrupt file, unsupported version and offline local import.
- Performance tests: large fixtures and sustained navigation; no unbounded cache growth or leaked textures after closing a recording.

## 17. Non-goals and open decisions

Non-goals for v1: training/fine-tuning, cloud model inference, account systems, public user-upload hosting, arbitrary graph execution, 3D biological brain simulation, weight visualization at billion-parameter scale, reconstructing hidden reasoning, claiming causal neuron attribution, supporting every runtime or every checkpoint.

Open decisions: final product name, source license, exact first tested checkpoint, minimum supported browsers, distribution of local Python dependencies, whether to add a native desktop wrapper, and whether users should eventually publish traces to a public gallery. None block the standalone snapshot viewer.

## 18. Technical references

- PyTorch module hooks: https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html
- Hugging Face model outputs: https://huggingface.co/docs/transformers/main/en/main_classes/output
- Hugging Face intermediate output tracing: https://huggingface.co/docs/transformers/model_output_tracing
- PixiJS v8 migration and renderer conventions: https://pixijs.com/8.x/guides/migrations/v8
- pixi-viewport camera: https://github.com/pixijs-userland/pixi-viewport
- safetensors specification: https://github.com/safetensors/safetensors

The framework choices and format above are proposed design decisions. APIs, adapter details, model compatibility, performance and the sample hook must be validated during implementation; this specification is not a claim that a working prototype already exists.

## 19. Research roadmap

Functional localization, human brain alignment (Phase 5) and the comparative cognitive atlas UI (Phase 6) are experimental and live in [`research-roadmap.md`](research-roadmap.md). The only commitment in this spec is a reserved, optional `research/` namespace in `.natlas`: readers must ignore it when absent or unsupported, and it never blocks the base viewer.
