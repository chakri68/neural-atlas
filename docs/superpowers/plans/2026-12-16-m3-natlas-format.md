# Milestone 3 — `.natlas` Format v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Captures write an immutable, validated `.natlas` archive with token roles, streamed activation chunks, `stats.json` and checksums, plus `neural-atlas validate` / `inspect` and committed fixtures that the browser reader (Milestone 4) will test against.

**Architecture:** The capture loop streams each forward pass into a chunk sink, which writes bounded safetensors chunk files to a temp directory. After capture, `stats.json` is computed one layer at a time from those chunks. A packer then writes a ZIP (STORE only) with the JSON metadata, the chunks and `checksums.json`, and renames it into place atomically. A validator checks archive safety, checksums, JSON Schemas (kept in `packages/trace-schema/`, shared with TypeScript later) and tensor consistency. The raw capture format from Milestones 1–2 is retired.

**Tech Stack:** Python 3.12, PyTorch CPU, Transformers 5.27, safetensors, NumPy, `jsonschema` (new runtime dependency), stdlib `zipfile`/`hashlib`; JSON Schema draft 2020-12.

**Spec:** `docs/spec.md` §5 (timeline semantics), §8 (format, stats.json, verification rule), §9 (bounded memory, observation-only hooks), §14 (archive safety limits). Decisions and follow-ups: `docs/visualisation-findings.md` (Decisions 1–4, "Follow-ups for Milestone 3" a–e).

## Global Constraints

- Run from `python/` with `uv run ...`; `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .` pass at every commit. TDD for every code task.
- Archive: ZIP, every entry `ZIP_STORED` (no compression), ZIP64 allowed. Entry order: `manifest.json` first, `checksums.json` last. Written to a temp file in the destination folder, then `os.replace`d into place. An existing destination is refused **before** the model loads.
- Entry names, exactly: `manifest.json`, `model.json`, `tokens.json`, `events.json`, `tensors/index.json`, `tensors/mlp/layer_{LLL:03d}/chunk_{CCC:03d}.safetensors`, `stats.json`, `checksums.json`.
- `manifest.json` keys: `format` = `"natlas"`, `schema_version` = `"1.0.0"`, `trace_id` (uuid4 string), `status` ∈ {`complete`, `partial`, `cancelled`} (writer only emits `complete`), `provenance` ∈ {`recorded`, `synthetic`}, `created_at` (ISO-8601 UTC), `model` {`architecture`, `family`, `checkpoint`, `revision` (resolved commit hash or null), `num_layers`, `hidden_size`, `intermediate_size`, `vocab_size`}, `runtime` {`name`, `torch_version`, `transformers_version`, `python`, `device`, `compute_dtype`, `attention_backend`}, `capture` {`tensor_kinds`: [`"mlp.intermediate"`], `storage_dtype`, `batch_size`: 1, `use_cache`: true, `decoding`: `"greedy"`, `max_new_tokens`, `chat_template` (bool), `stop_reason`}, `text` {`prompt`, `answer`}, `layout_version` = `"1"`, `files` {`model`, `tokens`, `events`, `tensors`, `stats`, `checksums`} → the entry names above.
- `tokens.json`: list of `{position, token_id, piece, phase ∈ {prompt, generated}, role ∈ {special, template, content, generated}, recorded}`. Role rules: a token id in `tokenizer.all_special_ids` → `special`, which overrides everything else. Otherwise, in the prompt: with a chat template, tokens whose character offsets lie inside the user's content span → `content`, all others → `template`; without a template, all → `content`. Generated tokens → `generated`. **Content positions** = recorded positions with role `content` or `generated`.
- Chunks: one safetensors tensor named `values`, shape `[n_positions, width]`, little-endian, `storage_dtype`; safetensors metadata `{"kind", "layer", "position_start"}`. Positions per chunk = `max(1, floor(4 MiB / (width × bytes_per_value)))`. Chunks cover recorded positions `0..R-1` contiguously, in order.
- `tensors/index.json`: `{"chunks": [{kind, layer, entry, tensor: "values", position_start, position_end (exclusive), shape, dtype}]}`.
- `stats.json`: `{"pct_levels": [1,5,25,50,75,95,99,99.9,100], "kinds": {"mlp.intermediate": {"layers": [{layer, percentiles_all, percentiles_content (null if no content positions), count_all, count_content, nonfinite, max: {value, position, unit}, hist: {edges, counts, below}, token_rms}], "shared_content_percentiles", "excluded_positions"}}}`. `token_rms` has one entry per recorded position, with null for non-finite values. All JSON is written with `allow_nan=False`.
- `checksums.json`: `{"algorithm": "sha256", "entries": {name: lowercase hex}}` covering every entry except itself.
- Default colour scale (findings Decision 1): `to_unit(..., "symlog", stats)` uses `c = p50` and ceiling **p99.9** (`percentiles[7]`), clipped to [0, 1]; callers pass content-position percentiles when available.
- Validator limits (spec §14): ≤ 100,000 entries; each JSON entry ≤ 64 MiB; total declared size ≤ 4 GiB; reject duplicate names, absolute paths, `..` segments, backslashes, encrypted entries, any entry not `ZIP_STORED`, unknown `format`, and `schema_version` major ≠ 1.
- Synthetic fixtures set `provenance: "synthetic"` and say so in `examples/README.md`.

## Review Focus

- A prompt whose content appears twice in the rendered template text (e.g. the content is `"user"`) must still mark exactly the real content span — test in Task 1.
- A capture interrupted mid-run (exception in the model forward) must leave no `.natlas` file and no temp files in the destination folder — test in Task 4.
- A capture whose recorded positions exceed one chunk must split into several chunks with contiguous ranges, and the values must round-trip exactly — test in Task 2.
- An archive whose checksum is right but whose safetensors header declares a shape that disagrees with `tensors/index.json` must fail validation — test in Task 5.
- A recording with zero content positions (raw mode, prompt of only special tokens, 1 new token) must produce `percentiles_content: null` without crashing — test in Task 3.

---

### Task 1: Token roles and pinned revision

**Files:**
- Create: `python/neural_atlas/capture/roles.py`
- Modify: `python/neural_atlas/capture/generate.py` (`TokenRecord` gains `role: str`; `run_capture` accepts `prompt_roles: list[str] | None`, default all `"content"`), `python/neural_atlas/cli.py` (compute roles; store `revision` = `getattr(model.config, "_commit_hash", None)` when `--revision` is not given)
- Test: `python/tests/test_roles.py`

**Interfaces:**
- Produces: `prompt_token_roles(tokenizer, prompt: str, *, chat_template: bool) -> tuple[list[int], list[str]]`, which returns the prompt ids and one role per id. With a template, render it with `tokenize=False` and `add_generation_prompt=True`, then locate the content span as the **last** occurrence of the user's content string in the rendered text (the content is inserted once, after any template text). Tokenize the rendered text with `return_offsets_mapping=True, add_special_tokens=False`. A token is `content` if its offset range lies within the span. Special ids → `special`. Raises `ValueError` if the content cannot be found.
- `TokenRecord.role` is consumed by Tasks 3 and 4.

- [ ] **Step 1: Failing tests** (`test_roles.py`). Use a real small fast tokenizer with a chat template, downloaded on first use and cached: `HuggingFaceTB/SmolLM2-135M-Instruct`. Mark these tests with `@pytest.mark.network` and register the marker in pyproject (they run by default and skip if the download fails).
  - `test_template_roles`: prompt "What is the capital of India?" → the content tokens decode back to exactly the prompt text, every non-content prompt token is `template` or `special`, and at least one `template` token exists.
  - `test_content_equal_to_template_word`: the prompt `"user"` → exactly the tokens of the final occurrence are `content`.
  - `test_raw_mode_all_content_except_special`.
  - `test_generated_tokens_get_generated_role` (uses `tiny_gemma` with `prompt_roles` passed; the last token's role is `generated`; an eos id in `special_ids` yields `special`). `run_capture` gains a keyword `special_ids: set[int] | None` for this.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement roles, the `run_capture` changes and the CLI changes (the CLI now gets ids **and** roles from `prompt_token_roles`, replacing its current tokenization branch).
- [ ] **Step 4:** Run the full suite and lint; all must pass.
- [ ] **Step 5:** Commit: "Add token roles and pin model revision".

### Task 2: Streaming chunk sink

**Files:**
- Create: `python/neural_atlas/natlas/__init__.py`, `python/neural_atlas/natlas/chunks.py`
- Modify: `python/neural_atlas/capture/recorder.py` (the recorder hands each layer's per-forward `[q, width]` tensor to a sink), `python/neural_atlas/capture/generate.py` (`run_capture(..., sink=None)`; with no sink, it keeps today's in-memory behaviour so the existing tests stay unchanged)
- Test: `python/tests/test_chunks.py`

**Interfaces:**
- Produces: `positions_per_chunk(width: int, bytes_per_value: int) -> int`. `class ChunkSink`: `__init__(self, directory: Path, widths: dict[int, int], storage_dtype: torch.dtype, kind: str = "mlp.intermediate")`; `append(layer: int, positions: list[int], values: torch.Tensor) -> None`; `close() -> list[ChunkInfo]` flushes the remaining buffers. The `ChunkInfo` dataclass has `kind, layer, entry, position_start, position_end, shape, dtype, path`, where `entry` is the archive name and `path` is the temp file. The sink holds at most one chunk's worth of positions per layer in memory. `append` raises if positions are not contiguous with what the layer already holds.
- `read_layer(chunks: list[ChunkInfo], layer: int) -> torch.Tensor` concatenates one layer's chunks. It is used by Task 3 and by tests.
- `CaptureResult` gains `chunks: list[ChunkInfo] | None` (set when a sink was used, in which case `activations` is `{}`).

- [ ] **Step 1: Failing tests:**
  - `test_positions_per_chunk`: (6912, 2) → 303; (40, 2) → 52428; (10**9, 2) → 1.
  - `test_sink_splits_and_round_trips`: monkeypatch the chunk byte target to 64 bytes. Capture with `tiny_gemma`, `max_new_tokens=6`, once with a sink and once without. Each layer has several chunks with contiguous `[start, end)` ranges covering `0..R-1`, `read_layer` equals the in-memory activations exactly, and the file names follow the Global Constraints pattern.
  - `test_sink_rejects_gap`.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement. Make the 4 MiB target a module constant `CHUNK_TARGET_BYTES` so tests can monkeypatch it.
- [ ] **Step 4:** Run the full suite and lint; all must pass.
- [ ] **Step 5:** Commit: "Stream activations to bounded chunk files".

### Task 3: `stats.json` builder and the p99.9 symlog ceiling

**Files:**
- Create: `python/neural_atlas/natlas/stats_json.py`
- Modify: `python/neural_atlas/analysis/stats.py` (`to_unit` symlog ceiling → p99.9; update its docstring and tests; document the percentile transform's (0, 0) anchor in its docstring)
- Test: `python/tests/test_stats_json.py`, `python/tests/test_stats.py` (update)

**Interfaces:**
- Consumes: `layer_stats`, `token_rms` (stats.py); `read_layer`, `ChunkInfo` (Task 2); `TokenRecord.role` (Task 1).
- Produces: `build_stats(chunks: list[ChunkInfo], tokens: list[TokenRecord], kind: str = "mlp.intermediate") -> dict`, exactly the `stats.json` shape in the Global Constraints. It processes one layer at a time. `max.unit` and `max.position` give the location of the largest finite |x|.

- [ ] **Step 1: Failing tests:**
  - `test_symlog_ceiling_is_p999`: values above p99.9 map to 1.0, and values at p99.9 map to 1.0 (±1e-6).
  - `test_build_stats_shape_and_content_split`: from a synthetic `ChunkInfo` list (write chunks with `ChunkSink` from hand-made tensors) where positions 0–1 are `special`/`template` and hold the layer max. Check `percentiles_all[-1]` = that max, `percentiles_content[-1]` < it, `max.position` ∈ {0, 1}, `excluded_positions == [0, 1]`, `len(token_rms) == R`, and that the dict passes `json.dumps(..., allow_nan=False)`.
  - `test_no_content_positions_gives_null`.
  - `test_nonfinite_token_rms_is_null` (inject an inf).
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full suite and lint; all must pass.
- [ ] **Step 5:** Commit: "Build stats.json and move symlog ceiling to p99.9".

### Task 4: `.natlas` writer, JSON Schemas and capture integration

**Files:**
- Create: `packages/trace-schema/schema/manifest.schema.json`, `model.schema.json`, `tokens.schema.json`, `events.schema.json`, `tensor-index.schema.json`, `stats.schema.json`, `checksums.schema.json` (draft 2020-12, `additionalProperties: false` at the top level of each), `packages/trace-schema/README.md`; `python/neural_atlas/natlas/writer.py`, `python/neural_atlas/natlas/reader.py`
- Modify: `python/pyproject.toml` (add `jsonschema>=4.21`; package the schemas by reading them from the repo path `../packages/trace-schema/schema` resolved relative to the module, and fail clearly if missing); `python/neural_atlas/cli.py` (`capture` and `capture-suite` write `<out>.natlas` via the sink + writer; `--out` must end in `.natlas`; suite outputs are `<out-dir>/<id>.natlas`, and `suite.py` checks for that file when deciding `skipped-existing`)
- Delete: `python/neural_atlas/capture/raw_writer.py` and its tests, once nothing imports it (Task 6 moves the report to `.natlas`; until then keep a re-export shim **only if** the report still needs it, and remove it in Task 6)
- Test: `python/tests/test_natlas_writer.py`

**Interfaces:**
- Produces: `write_natlas(result: CaptureResult, out_path: Path, metadata: dict) -> Path`. `metadata` supplies `provenance`, `model`, `runtime`, `capture`, `text`; the writer fills in `format`, `schema_version`, `trace_id`, `status`, `created_at`, `layout_version`, `files`. It builds `model.json` from `result.points` (each component carries `kind`, `width`, `module_path`, `hook`, `semantics: "input to down_proj: act(gate_proj(x)) * up_proj(x)"`). It needs `result.chunks`.
- `open_natlas(path: Path) -> NatlasArchive` with `.manifest`, `.model`, `.tokens`, `.events`, `.tensor_index`, `.stats`, `.layer(layer: int) -> torch.Tensor`, used by Task 5, Task 6 and the tests.
- `load_schema(name: str) -> dict`.

- [ ] **Step 1: Failing tests:**
  - `test_write_and_read_round_trip`: `tiny_gemma` capture with a sink, then `write_natlas`, then `open_natlas`. Layer values equal the in-memory capture, the entries appear in the Global Constraints order with every entry `ZIP_STORED`, `manifest.format == "natlas"`, each JSON entry validates against its schema, and `checksums.json` hashes match.
  - `test_failure_leaves_nothing`: monkeypatch the packer to raise mid-write. No `.natlas` file and no temp file remain in the destination folder.
  - `test_refuses_existing_destination`.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement the schemas, writer, reader and CLI integration. Existing CLI and suite tests are updated to `.natlas` outputs.
- [ ] **Step 4:** Run the full suite and lint; all must pass.
- [ ] **Step 5:** Commit: "Write .natlas archives with shared JSON Schemas".

### Task 5: `validate` and `inspect` commands

**Files:**
- Create: `python/neural_atlas/natlas/validate.py`
- Modify: `python/neural_atlas/cli.py` (`neural-atlas validate PATH` exits 0 if valid, 1 with one line per problem otherwise; `neural-atlas inspect PATH` prints the model, token counts with role counts, prompt and answer, layers × width, chunk count, size, and stats headline (layer 0 p50/p99/p99.9/max))
- Test: `python/tests/test_validate.py`

**Interfaces:**
- Produces: `validate_natlas(path: Path) -> list[str]` (problems; empty = valid). Checks, in order: ZIP safety limits from the Global Constraints, required entries present, checksums, schema validity, schema major version, tensor index ↔ safetensors header (bounded header parse: the first 8 bytes give the header length, which must be ≤ 1 MiB and fit within the entry; then dtype, shape, data offsets within bounds), chunk coverage contiguous `0..R-1` per layer with R = number of `recorded` tokens, token positions `0..N-1` in order, and exactly one unrecorded token, the last.
- Each check yields messages, never exceptions, for bad input.

- [ ] **Step 1: Failing tests.** Build a valid archive once (fixture), then derive corrupt copies by rewriting the ZIP in Python. Each test asserts that one specific message substring appears:
  - flipped byte in a chunk → "checksum";
  - entry named `../evil` → "path";
  - duplicate entry name → "duplicate";
  - a DEFLATE entry → "compression";
  - manifest `schema_version` `"2.0.0"` (checksums recomputed) → "schema_version";
  - safetensors header shape `[n, width+1]` with checksums recomputed → "shape";
  - missing chunk for one layer (checksums and index recomputed) → "coverage";
  - a valid archive gives `[]`;
  - `inspect` on a valid archive exits 0 and prints the checkpoint name.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full suite and lint; all must pass.
- [ ] **Step 5:** Commit: "Add natlas validate and inspect".

### Task 6: Fixtures, suite re-capture, report on `.natlas`, docs

**Files:**
- Create: `python/scripts/make_fixtures.py`, `examples/fixtures/` (output), `examples/README.md`
- Modify: `python/neural_atlas/analysis/report.py` (`load_capture` reads `.natlas` via `open_natlas`; suite-dir discovery finds `*.natlas`); `python/tests/test_report.py`; remove any raw-format leftovers; `docs/spec.md` (§8: tiles optional in v1, see Ruling below; mark the illustrative manifest as superseded by `packages/trace-schema`); `docs/visualisation-findings.md` (tick follow-ups a–d as done in M3); `docs/README.md` (list `packages/trace-schema` and `examples/`)
- Test: `python/tests/test_fixtures.py`

**Interfaces:**
- `make_fixtures.py` writes deterministic fixtures from the tiny random Gemma (seeded) with `provenance: "synthetic"`:
  - `examples/fixtures/tiny-valid.natlas`;
  - corrupt variants `tiny-bad-checksum.natlas`, `tiny-bad-path.natlas`, `tiny-bad-version.natlas`, `tiny-bad-shape.natlas`;
  - `examples/fixtures/expected.json`, holding the expected layer 0 values (first 3 positions × first 8 units as floats), the token list and the stats headline, for cross-language tests in M4.

  Each fixture must be ≤ 200 KB. Reuse the corruption helpers from Task 5's tests by moving them into `neural_atlas/natlas/testing.py`.
- Ruling to write into spec §8: "Tiles are optional in format v1. When `tiles/index.json` is absent, the viewer derives coarser levels by max-|x| pooling of stored raw chunks in a Web Worker. This is display aggregation of recorded values, not model computation."

- [ ] **Step 1: Failing tests** (`test_fixtures.py`): running `make_fixtures.py` into a temp dir yields files byte-identical to the committed ones (determinism; fix `trace_id`/`created_at` via a `--deterministic` flag); `validate_natlas` returns `[]` for `tiny-valid` and the expected substring for each bad fixture. Report test: two `.natlas` captures of different lengths produce the same figure set as before.
- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement, generate and commit the fixtures, update the report, update the docs.
- [ ] **Step 4:** Run the full suite and lint; all must pass.
- [ ] **Step 5: Re-capture the real suite:** `uv run neural-atlas capture-suite --model google/gemma-3-1b-it --suite prompts/gemma-suite.json --out-dir ../captures/gemma-3-1b-natlas`. Expect 10 statuses `captured`. Then run `uv run neural-atlas validate` on each file (all valid) and `inspect` on one (paste into the report).
- [ ] **Step 6:** Commit: "Add natlas fixtures, move report to natlas, update docs".
