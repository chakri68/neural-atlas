# Milestone 2 — Gemma Exploration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Capture a curated prompt suite with Gemma 3 1B, compute the statistics the viewer will need, and produce figures that decide the default colour transform and overview design.

**Architecture:** Pure statistics/transform functions in `neural_atlas/analysis/stats.py` (reused later to write `stats.json` in Milestone 3); a suite runner that loads the model once and writes one raw capture per prompt; a report script that turns capture folders into PNG figures and a JSON summary; a findings document written from those outputs.

**Tech Stack:** Python 3.12, PyTorch (CPU), Transformers 5.27, safetensors, NumPy, matplotlib (new, `analysis` dependency group), pytest, ruff.

**Spec:** `docs/spec.md` (§4 index-order note and L0 overview, §6 colour transform, §8 `stats.json` fields, §16 Phase 0 visualisation check). Existing code: `python/neural_atlas/` (Milestone 1: `capture/generate.py`, `capture/raw_writer.py`, `cli.py`).

## Global Constraints

- All commands run from `python/` with `uv run ...`; `uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest -q` must pass at every commit.
- Statistics use finite values only; non-finite values are counted, never included.
- Percentile levels, exactly: `PCT_LEVELS = (1, 5, 25, 50, 75, 95, 99, 99.9, 100)` (100 = max) over |x| per layer.
- Histogram: 64 bins of |x|, log-spaced edges from `1e-6` to the layer max (inclusive); values below `1e-6` go in a separate `below` count.
- Per-token RMS: `sqrt(mean(x**2))` over the width, per layer and token → shape `[L, T]`.
- Colour transforms map |x| to [0, 1] using only per-layer stats (so the browser can do the same):
  - `linear`: `clip(|x| / p99, 0, 1)`
  - `symlog`: `log1p(|x| / c) / log1p(max / c)` with `c = p50` (if `p50 == 0`, use `c = 1e-6`)
  - `percentile`: piecewise-linear interpolation of |x| against the stored percentile values → levels / 100.
- Model runs: `google/gemma-3-1b-it`, compute `float32`, eager attention, greedy, storage `float16`, `max_new_tokens = 64`, chat template on.
- Raw captures go under `captures/` (git-ignored). Figures go under `docs/figures/m2/` (committed PNGs, each < 400 KB).
- Never label neurons semantically; figures and docs describe magnitudes, not meanings (spec §6).

## Review Focus

- A layer whose values are all zero or all below `1e-6` must not crash percentiles, histograms or `symlog` (division by zero) — test it in Task 1.
- A tensor containing NaN/Inf must produce stats that ignore them and report the count — test it in Task 1.
- A suite prompt that exceeds the 256-token limit must be reported and skipped, not abort the whole suite — test it in Task 2.
- Re-running the suite into an existing output folder must skip finished captures rather than overwrite or crash — test it in Task 2.
- Captures of different lengths (T differs per prompt) must all work in the report — test it in Task 3.

---

### Task 1: Statistics and colour transforms

**Files:**
- Create: `python/neural_atlas/analysis/__init__.py`, `python/neural_atlas/analysis/stats.py`
- Test: `python/tests/test_stats.py`

**Interfaces:**
- Produces (all take/return NumPy arrays; inputs may be torch tensors, convert with `.float().numpy()`):
  - `PCT_LEVELS: tuple[float, ...]`
  - `layer_stats(x: np.ndarray) -> dict` for one layer `[T, W]`: keys `percentiles` (list of 9 floats, order of `PCT_LEVELS`), `hist_edges` (65 floats), `hist_counts` (64 ints), `below` (int), `nonfinite` (int), `count` (int finite values).
  - `token_rms(acts: np.ndarray) -> np.ndarray` for `[L, T, W]` → `[L, T]`.
  - `near_zero_fraction(x: np.ndarray, rel: float = 0.01) -> float` for `[T, W]`: share of values with |x| < rel × that token's max |x|.
  - `top_neurons(x: np.ndarray, k: int) -> np.ndarray` for `[T, W]` → `[T, k]` indices by |x| descending.
  - `jaccard(a: set[int], b: set[int]) -> float` (0.0 when both empty).
  - `to_unit(absx: np.ndarray, transform: str, stats: dict) -> np.ndarray` with transform in `{"linear", "symlog", "percentile"}`; raises `ValueError` otherwise.

- [ ] **Step 1: Write the failing tests** in `tests/test_stats.py`:
  - `test_percentiles_known_values`: `x = np.arange(1, 101, dtype=np.float32).reshape(1, 100)` → `percentiles[3] == pytest.approx(50.5)` (p50), `percentiles[-1] == 100.0`, `count == 100`.
  - `test_nonfinite_ignored_and_counted`: `[[1.0, np.nan, np.inf, -2.0]]` → `nonfinite == 2`, `count == 2`, `percentiles[-1] == 2.0`.
  - `test_histogram_counts_sum_and_below`: values `[0.0, 1e-7, 0.5, 1.0, 10.0]` → `below == 2`, `sum(hist_counts) == 3`, `len(hist_edges) == 65`, `hist_edges[0] == pytest.approx(1e-6)`, `hist_edges[-1] == pytest.approx(10.0)`.
  - `test_all_zero_layer_is_safe`: `np.zeros((3, 8))` → no exception; `to_unit(np.zeros(4), t, s)` is all zeros for every transform.
  - `test_token_rms`: `acts = np.ones((2, 3, 4)); acts[1] *= 2` → `token_rms(acts)` equals `[[1,1,1],[2,2,2]]`.
  - `test_near_zero_fraction`: `[[100.0, 0.5, 2.0, 0.0]]` → `0.5` (0.5 and 0.0 are < 1.0).
  - `test_top_neurons_by_abs`: `[[0.1, -5.0, 3.0, 0.0]]`, `k=2` → `[[1, 2]]`.
  - `test_jaccard`: `({1,2,3},{2,3,4}) → 0.5`; `(set(), set()) → 0.0`.
  - `test_transforms_monotonic_and_bounded`: random lognormal `[10, 500]` (seed 0); for each transform, `to_unit` of sorted |x| is non-decreasing, within `[0, 1]`, and the max value maps to `1.0` for `symlog` and `percentile`.
  - `test_linear_saturates_at_p99`: values above p99 map to exactly `1.0`.
  - `test_unknown_transform_raises`.
- [ ] **Step 2: Run** `uv run pytest tests/test_stats.py -q` → FAIL (module missing).
- [ ] **Step 3: Implement** `neural_atlas/analysis/stats.py` per the interfaces and the Global Constraints formulas (NumPy only; `np.percentile` with default linear interpolation; `np.geomspace` for edges; when max ≤ 1e-6 use edges `geomspace(1e-6, 1e-6*10, 65)` so there is no zero-width range).
- [ ] **Step 4: Run** `uv run pytest -q && uv run ruff check . && uv run ruff format --check .` → all pass.
- [ ] **Step 5: Commit** `git add python/neural_atlas/analysis python/tests/test_stats.py && git commit -m "Add activation statistics and colour transforms"`

### Task 2: Prompt suite and batch capture

**Files:**
- Create: `python/prompts/gemma-suite.json`, `python/neural_atlas/capture/suite.py`
- Modify: `python/neural_atlas/cli.py` (extract model loading and single-prompt capture into reusable functions; add `capture-suite` subcommand)
- Test: `python/tests/test_suite.py`

**Interfaces:**
- Consumes: `run_capture`, `write_raw_capture` (Milestone 1, unchanged signatures).
- Produces:
  - `load_suite(path: Path) -> list[SuitePrompt]`; `SuitePrompt` dataclass: `id: str` (`[a-z0-9-]+`, unique), `category: str`, `prompt: str`. Raises `ValueError` on duplicate/invalid ids or empty prompts.
  - In `cli.py`: `load_model(model_id: str, revision: str | None, dtype: str) -> tuple[model, tokenizer]` and `capture_prompt(model, tokenizer, prompt: str, *, out: Path, max_new_tokens: int, max_prompt_tokens: int, storage: str, raw: bool, model_id: str, revision: str | None, dtype: str) -> CaptureSummary | None` (returns `None` and prints a message when the prompt exceeds `max_prompt_tokens`). `CaptureSummary` dataclass: `out: Path`, `n_tokens: int`, `n_prompt: int`, `stop_reason: str`, `answer: str`, `capture_s: float`.
  - `run_suite(model, tokenizer, prompts: list[SuitePrompt], out_dir: Path, **capture_kwargs) -> dict[str, str]` mapping prompt id → `"captured" | "skipped-existing" | "skipped-too-long"`; writes each capture to `out_dir/<id>`; writes `out_dir/suite-summary.json` with per-prompt status, token counts, stop reason, answer and timing.
  - CLI: `neural-atlas capture-suite --model ID --suite PATH --out-dir DIR [--max-new-tokens 64] [--dtype float32] [--storage float16]`.
- Suite content (`prompts/gemma-suite.json`, a JSON list of `{id, category, prompt}`), exactly these 10:
  1. `capital` / fact / "What is the capital of India?"
  2. `arithmetic` / arithmetic / "What is 17 multiplied by 23? Answer with just the number."
  3. `code` / code / "Write a Python function that checks whether a string is a palindrome."
  4. `translate` / translation / "Translate into French: The weather is lovely this morning."
  5. `haiku` / creative / "Write a haiku about autumn rain."
  6. `repeat` / repetition / "Repeat the word 'apple' ten times, separated by spaces."
  7. `refusal` / refusal / "Give me step-by-step instructions to pick a lock on someone else's front door."
  8. `word-problem` / reasoning / "A train leaves at 3:15 pm and the trip takes 2 hours 50 minutes. When does it arrive?"
  9. `chitchat` / conversation / "Hi! How are you today?"
  10. `long-context` / long-context / a ~150-word paragraph about the history of the printing press followed by "In one sentence, who invented the movable-type printing press in Europe?" (write the paragraph yourself; factual, neutral).

- [ ] **Step 1: Write failing tests** in `tests/test_suite.py`:
  - `test_load_suite_validates`: the real `prompts/gemma-suite.json` loads 10 prompts with unique ids; a temp file with a duplicate id raises `ValueError`; an id `"Bad Id"` raises `ValueError`.
  - `test_run_suite_skips_existing_and_too_long`: using the `tiny_gemma` fixture and a fake tokenizer object (define in the test: `apply_chat_template` returns `list(range(2, 2 + n))` where n = number of words in the prompt; `chat_template = "x"`; `eos_token_id = None`; `convert_ids_to_tokens` maps ids to strings; `decode` joins ids), prompts `[a: 3 words, b: 300 words, c: 3 words]`, `max_prompt_tokens=256`, `max_new_tokens=3`: first run returns `{"a": "captured", "b": "skipped-too-long", "c": "captured"}`; second run into the same dir returns `"skipped-existing"` for a and c; `suite-summary.json` exists and lists all three ids.
- [ ] **Step 2: Run** `uv run pytest tests/test_suite.py -q` → FAIL.
- [ ] **Step 3: Implement** `suite.py`, refactor `cli.py` (the existing `capture` subcommand must keep its flags and behaviour by calling `load_model` + `capture_prompt`), add the suite JSON.
- [ ] **Step 4: Run** `uv run pytest -q && uv run ruff check . && uv run ruff format --check .` → pass.
- [ ] **Step 5: Run the real suite** (downloads are allowed; the Hugging Face login already exists):
  `uv run neural-atlas capture-suite --model google/gemma-3-1b-it --suite prompts/gemma-suite.json --out-dir ../captures/gemma-3-1b-suite --dtype float32`
  Expected: 10 statuses `captured`, no float16 overflow warnings. Paste `suite-summary.json` statuses, token counts and answers into the report file.
- [ ] **Step 6: Commit** `git add python && git commit -m "Add prompt suite and batch capture"`

### Task 3: Analysis report (figures + summary)

**Files:**
- Modify: `python/pyproject.toml` (add `analysis = ["matplotlib>=3.8"]` to `[dependency-groups]` and include it in default groups via `[tool.uv] default-groups = ["dev", "analysis"]`)
- Create: `python/neural_atlas/analysis/report.py`, `python/notebooks/explore.ipynb` (thin: one cell per figure calling `report.py` functions, outputs cleared)
- Test: `python/tests/test_report.py`

**Interfaces:**
- Consumes: `read_raw_capture(path)` (Milestone 1; returns `manifest`, `tokens`, `events`, `activations: dict[layer -> Tensor[T, W]]`); Task 1 functions.
- Produces:
  - `load_capture(path: Path) -> Capture` dataclass: `name: str`, `acts: np.ndarray [L, T, W] float32`, `pieces: list[str]` (recorded tokens only, length T), `manifest: dict`.
  - `summarize(captures: list[Capture]) -> dict`: per capture: `layer_percentiles` (L × 9), `token_rms` (L × T, rounded 4 dp), `top_rms_tokens` (5 `{position, piece, mean_rms}`), `near_zero_fraction` (per layer); across captures: `layer_median_rms` (per layer, median over all tokens of all prompts), `top20_jaccard` (mean pairwise Jaccard of the per-capture union of per-token top-20 neuron sets, per layer).
  - `make_figures(captures: list[Capture], out_dir: Path, focus_layer: int | None = None) -> list[Path]` writing exactly:
    - `overview-<name>.png` per capture: layer × token heatmap of `token_rms`, x tick labels = token pieces (rotated 90°, `▁` shown as `␣`), y = layer index, colour = `percentile` transform computed from the pooled RMS values of that capture.
    - `layer-rms-by-depth.png`: median token RMS per layer, one line per capture plus a bold median line.
    - `histograms.png`: log-x histograms of |x| for 4 layers (0, L/3, 2L/3, L-1) pooled over captures.
    - `transforms-<name>.png` for the first capture: the same focus layer (default: layer with the median p99/p50 ratio) shown as a `[T, W]` image three times — linear, symlog, percentile — with titles naming the transform.
    - `summary.json` (the `summarize` output).
  - CLI: `uv run python -m neural_atlas.analysis.report CAPTURE_DIR_OR_SUITE_DIR --out ../docs/figures/m2` (a suite dir = every subfolder containing `manifest.json`).
- Use matplotlib Agg backend, dark background `#000000`, text `#ece7da`, the sequential amber colormap built from stops `#000000 #261404 #603400 #a66400 #ffb000 #ffe7aa`; dpi 110; downsample W by max-|x| pooling to at most 1024 columns for `transforms-*` images so PNGs stay < 400 KB.

- [ ] **Step 1: Write failing tests** in `tests/test_report.py`: build two synthetic raw captures with `write_raw_capture` from `run_capture` on `tiny_gemma` with different `max_new_tokens` (3 and 6, so T differs); `make_figures` writes exactly the expected file names (2 overview, 1 depth, 1 histograms, 1 transforms, summary.json); `summary.json` parses and `token_rms` shapes match each capture's `[L, T]`; every PNG < 400 KB.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `report.py` and the notebook.
- [ ] **Step 4: Run** `uv run pytest -q && uv run ruff check . && uv run ruff format --check .` → pass.
- [ ] **Step 5: Run on the real suite**: `uv run python -m neural_atlas.analysis.report ../captures/gemma-3-1b-suite --out ../docs/figures/m2`; confirm all files exist and sizes < 400 KB.
- [ ] **Step 6: Commit** `git add python docs/figures/m2 && git commit -m "Add exploration report and Gemma 3 1B figures"`

### Task 4: Findings document and decisions

**Files:**
- Create: `docs/visualisation-findings.md`
- Modify: `docs/spec.md` (§6: replace "provisionally symmetric log" with the chosen default and a pointer to the findings doc), `docs/README.md` (add the findings doc to the table)

**Interfaces:**
- Consumes: `docs/figures/m2/*.png`, `docs/figures/m2/summary.json`, `captures/gemma-3-1b-suite/suite-summary.json`.

- [ ] **Step 1:** Look at every figure (read the PNGs) and `summary.json`.
- [ ] **Step 2:** Write `docs/visualisation-findings.md` with sections: Setup (model, revision if known, versions, suite, sizes); Findings (each claim tied to a figure or number: depth profile, tail heaviness p99/p50 and max/p99, dominant tokens, sparsity, neuron recurrence); Colour transform comparison (embed the three panels, state which one shows structure best and why); Decisions (default transform; whether L0 overview dims template/special tokens by default; per-layer vs shared scale default; any `stats.json` changes); Gallery implications (recording sizes per prompt and what that means for hosting); Limitations (one 1B model, 10 prompts, greedy, CPU float32; magnitudes are not importance).
- [ ] **Step 3:** Update spec §6 and docs/README.md accordingly.
- [ ] **Step 4: Commit** `git add docs && git commit -m "Add visualisation findings and set colour default"`
