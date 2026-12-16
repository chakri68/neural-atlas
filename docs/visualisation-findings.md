# Visualisation findings: Gemma 3 1B (Milestone 2)

This is the Phase 0 visualisation check from spec §16, and the decision point before the recording format is frozen. It sets the viewer's default colour transform and how the L0 overview behaves, using real recordings rather than guesses.

Everything below describes **magnitudes**: how large the recorded values are, where they are large, and how often. It does not say what any neuron or token "means". A large value is not evidence of importance (spec §6).

## Setup

| | |
|---|---|
| Model | `google/gemma-3-1b-it` (`gemma3_text`, 26 layers, hidden 1,152, MLP width 6,912). The revision was not pinned (`revision: null` in every manifest). |
| Runtime | PyTorch 2.15.0+cpu, Transformers 5.27.1, Python 3.12.3, CPU, float32 compute, eager attention |
| Generation | Greedy, chat template on, `max_new_tokens = 64` |
| Recorded tensor | `mlp.intermediate`: the input to `model.layers.N.mlp.down_proj` (forward pre-hook), i.e. the gated product, for all 26 layers, stored as float16 |
| Suite | 10 prompts (`captures/gemma-3-1b-suite/`, git-ignored): capital, arithmetic, code, translate, haiku, repeat, refusal, word-problem, chitchat, long-context. All 10 were captured; 5 stopped at end-of-sequence and 5 hit the 64-token limit. |
| Lengths | 31–204 tokens per recording (prompt part 16–191). The last generated token is never fed back through the model, so a recording holds `tokens − 1` positions (30–203). |
| Capture time | 1.6–13.6 s per prompt on CPU |
| Data quality | 0 non-finite values and no float16 overflow in any layer of any recording. The largest value is 380 (layer 0), far below the float16 limit of 65,504. |
| Outputs | Figures and `summary.json` in [`figures/m2/`](figures/m2/), made by `python/neural_atlas/analysis/report.py` |

One sanity check on the outputs: the model's arithmetic answer is wrong (it says 421; 17 × 23 = 391). Recordings show what the model did, not what is correct. Gallery captions must quote answers as recorded.

## Findings

### Depth profile

![Median token RMS by layer](figures/m2/layer-rms-by-depth.png)

- Median per-token RMS (pooled over all prompts) is highest at layer 0 (0.65). It falls to 0.19 at layer 1 and reaches its lowest point in the middle: 0.065 at layer 10 and 0.064 at layer 12. It then climbs to about 0.11–0.13 across layers 17–22, dips at layers 23–24 (0.087, 0.077) and jumps at the last layer (0.39 at layer 25).
- The profile is not smooth. It zigzags, with local peaks at layers 2, 6, 11, 17 and 22. The same shape holds for all 10 prompts: their curves stay inside a narrow band around the median.
- Typical magnitudes differ by about 10× across depth. Per-layer p99 runs from 0.205 (layer 12) to 2.18 (layer 0); the medians are in the table below.

### Tail heaviness

Per-layer statistics of |x|, taking the median over the 10 recordings:

| Layer | p50 | p99 | p99.9 | max | p99/p50 | max/p99 |
|---|---|---|---|---|---|---|
| 0 | 0.047 | 2.18 | 6.36 | 380 | 47 | 174 |
| 1 | 0.039 | 0.95 | 3.81 | 59.2 | 24 | 62 |
| 5 | 0.037 | 0.40 | 1.22 | 10.9 | 11 | 27 |
| 10 | 0.021 | 0.25 | 0.69 | 133 | 12 | 532 |
| 11 | 0.028 | 0.37 | 2.05 | 334 | 13 | 905 |
| 12 | 0.020 | 0.21 | 0.56 | 7.85 | 11 | 38 |
| 19 | 0.030 | 0.37 | 1.18 | 8.50 | 13 | 23 |
| 24 | 0.019 | 0.31 | 0.93 | 6.68 | 16 | 22 |
| 25 | 0.050 | 1.58 | 5.62 | 34.4 | 32 | 22 |

- Across all layers and recordings, p99/p50 runs from 9.8 to 52 and max/p99 from 12 to 1,065. A linear map scaled to the max would leave almost every cell black.
- The histograms below are on log axes and run from 1e-6 to the layer max. They show a single broad peak around |x| ≈ 0.01–0.1, with a long upper tail. In layer 0, a few isolated bins sit at |x| > 100.

![Pooled histograms of |x| for layers 0, 8, 17, 25](figures/m2/histograms.png)

- **The extreme maxima all come from the fixed chat-template prefix.** In layers 0, 1, 2, 4, 7, 9, 10 and 11, the layer max sits at position 0 (`<bos>`) or position 1 (`<start_of_turn>`). Examples: layer 0 has 380 at `<bos>`, layer 10 has 133 and layer 11 has 334, both at `<start_of_turn>`. Ignoring positions 0–3, the largest value in any recording is 6.1 for layer 10 and 7.0 for layer 11.
- These positions also shift the upper percentiles in short recordings. In layer 11, removing positions 0–3 lowers p99.9 by between 30% and 74%, depending on the prompt. Layers 0, 5, 12, 19, 24 and 25 change by less than 5%.

### Dominant tokens

- Positions 0–3 (`<bos>`, `<start_of_turn>`, `user`, `\n`) hold **bit-identical** activations in all 10 recordings. This is expected. The model is causal, so a position's activations depend only on the tokens up to it, and these four are the same in every chat-templated prompt. It is not a bug, and it doubles as a consistency check on the capture code.
- `top_rms_tokens` ranks positions by RMS averaged over all layers. On that ranking, `<start_of_turn>` at position 1 comes first in all 10 prompts, with the same value each time (0.5296). The `<end_of_turn>` that closes the user turn comes second in all 10 (0.245–0.265). The second `<start_of_turn>` (the one that opens the model's turn) and `<bos>` (0.2225) are usually in the top five as well.
- Position 1 has the highest RMS of all positions in layers 1, 2, 4, 7, 9, 10 and 11 in every recording.
- Template tokens also sit at the *bottom* of their rows. In the overviews, `<bos>` is near-black in most layers from 1 to 24. The `\n` at position 3 is the lowest or close to the lowest cell in nearly every layer, and it appears as the black row 3 in every transform panel.
- Outside the template, no single position dominates. The top content tokens vary by prompt, for example a digit in long-context, `Args` in code and `Il` in translate.

### Overview structure (L0)

![Overview, arithmetic](figures/m2/overview-arithmetic.png)

The other nine overviews: [capital](figures/m2/overview-capital.png), [chitchat](figures/m2/overview-chitchat.png), [code](figures/m2/overview-code.png), [haiku](figures/m2/overview-haiku.png), [long-context](figures/m2/overview-long-context.png), [refusal](figures/m2/overview-refusal.png), [repeat](figures/m2/overview-repeat.png), [translate](figures/m2/overview-translate.png), [word-problem](figures/m2/overview-word-problem.png).

- These figures colour per-token RMS with a percentile transform over the recording's **pooled** `[L, T]` RMS, so all layers share one scale. As a result, horizontal bands by depth dominate every overview: rows 0–4 and 25 are bright, and rows 10–14 are dark for every token.
- Layer index alone explains 44–72% of the variance of log RMS within a recording (repeat 0.44, long-context 0.72). That share is the depth profile, and it is the same in every prompt. Within-row token contrast is what differs between prompts, and the shared scale pushes it into the remaining range.
- Within-row structure is still visible in layers 16–22. Some generated tokens form bright vertical stripes there, for example in code, translate and long-context.
- In `repeat`, the generated `apple` tokens give a near-constant pattern along each row. The overview makes repetition obvious without any extra feature.

### Sparsity

- On average, 57% of values in a token's layer vector are below 1% of that token's largest value in the layer (`near_zero_fraction`, mean over recordings and layers).
- By layer, this runs from 0.46 (layer 15) to 0.84 (layer 0); layer 25 is 0.76. The measure is relative to each token's max, so the high figures in layers 0 and 25 partly reflect their large outliers.
- Any transform that makes most cells look "on" misrepresents this. Over half of the vector is close to zero relative to its peak.

### Neuron recurrence

Method: for each layer and each prompt, take the union of every position's top-20 units by |x|, then average the Jaccard overlap over all prompt pairs.

| Layer | Jaccard incl. positions 0–3 (`summary.json`) | Jaccard excl. 0–3 | Chance level for those set sizes |
|---|---|---|---|
| 0 | 0.33 | 0.30 | 0.036 |
| 10 | 0.20 | 0.15 | 0.038 |
| 12 | 0.18 | 0.13 | 0.039 |
| 19 | 0.18 | 0.13 | 0.038 |
| 25 | 0.32 | 0.25 | 0.020 |

- The same unit indices appear among the per-token top-20 far more often than chance: 3–12× chance. Overlap is highest at the first and last layers and lowest in layers 12–22.
- The shared template prefix inflates the figures in `summary.json`, by up to 0.07. Any future recurrence statistic should exclude it.
- This is a statement about **indices recurring among the largest magnitudes**. It says nothing about what those units do.

## Colour transform comparison

![Linear, symlog and percentile transforms, arithmetic layer 19](figures/m2/transforms-arithmetic.png)

The panel shows layer 19 of the arithmetic recording: the layer whose p99/p50 ratio is the median across layers. Columns are max-pooled 7:1 to fit, which brightens all three panels, the percentile panel most of all. The numbers below are unpooled, computed over every value of every recording:

| Transform (as defined for M2) | Mean output | Share of cells > 0.25 | Where p50 / p99 land (arithmetic) |
|---|---|---|---|
| `linear` (`|x| / p99`, clipped) | 0.07–0.15 | 6–20% | 0.02–0.09 / 1.0 |
| `symlog` (`c = p50`, ceiling = **max**) | 0.08–0.15 | 2–17% | 0.07–0.14 / 0.31–0.53 |
| `percentile` | 0.48 in every layer | 75% in every layer | 0.50 / 0.99 |

- **Linear** shows token rows and scattered high cells clearly. However, all of the top 1% saturates to one colour, and that 1% spans about 12× to 1,065× in magnitude (max/p99 over all layers and recordings). Most of the grid is near-black.
- **Percentile** looks the same in every layer and every recording because it equalises the histogram by construction. The median value is drawn at half brightness, which hides the 57% near-zero sparsity. Differences in magnitude disappear: p99 and a value 1,000× larger look almost identical. This makes it the most misleading of the three about magnitudes.
- **Symlog** is the only transform that keeps ordering across the whole range, tail included. It also makes the few index columns that stay high across many tokens stand out, which is the outlier-channel structure that spec §4 points to. Its weakness is the ceiling. Because it normalises to the layer **max**, one template outlier squashes the whole layer. In layers 10 and 11, where the max comes from `<start_of_turn>`, only 2% of cells exceed 0.25 and p99 lands at 0.31.
- Variant checked for the decision: symlog with `c = p50`, ceiling = **p99.9**, clipped above, with both statistics computed over non-template positions. Under it, p50 lands at 0.13–0.20 and p99 at 0.60–0.76 (arithmetic, layers 0, 1, 5, 10–12, 19, 24, 25). Over all recordings, mean output is 0.18–0.23 and 27–41% of cells exceed 0.25, on the same layers. Layer 11 now looks much like layer 19 rather than near-black, judged by eye from a scratch rendering that is not committed. Only the top 0.1% saturates.

## Decisions

1. **Default colour transform: symmetric log, with `c` = p50 and the ceiling at p99.9 (clipped above).** Both statistics are per layer and computed over content (non-template) positions. Justification: it is the only transform that keeps the 10–1,000× tail ordered, and it avoids percentile's false uniformity (mean 0.48 everywhere, despite 57% of values being near zero). Moving the ceiling from max to p99.9 removes the template-outlier squash in layers 10–11, where p99 moves from 0.31 to about 0.6. Linear and percentile stay available as options. The evidence is clear against percentile, but only moderate for symlog over linear. Linear would win if users mainly compare tokens within a layer and do not care about the tail. A study with real users of the viewer could change this.
2. **L0 overview dims template and special tokens by default: yes.** Positions 0–3 are identical in every recording. `<start_of_turn>` has the highest RMS in 10/10 prompts and sets the layer max in 6 of those 8 layers (1, 4, 7, 9, 10, 11); `<bos>` sets it in layers 0 and 2. The max is up to 1,065× p99 (median 905× in layer 11). `<bos>` and `\n` sit at the bottom of their rows. The template therefore takes up both ends of the scale without differing between recordings. "Dim" means drawn at reduced strength and left out of the overview's scale statistics. These columns stay present and selectable, and the inspector shows their raw values. A toggle restores full strength. Which tokens count as template comes from the role field in `tokens.json`, not from matching text. This decision would change if a later model's template tokens did not dominate the extremes.
3. **Default scale: per layer, for both the atlas and the L0 overview; the shared scale stays behind "Compare layers".** Typical magnitudes differ by about 10× across depth (p99 from 0.205 to 2.18; median RMS from 0.064 to 0.65), and layer index explains 44–72% of log-RMS variance. On a shared scale, every overview is mostly the same depth banding and rows 10–14 are dark for all tokens. The current overview figures use a shared, pooled scale, so they show exactly what the default will *not* look like. The overview row colour uses the same default transform, applied to that layer's per-token RMS over content positions. The evidence is mixed: the depth profile is real and worth seeing. That is why the toggle exists and the legend names the active scale.
4. **`stats.json` changes, all per tensor kind and layer:**
   - (a) Keep the 9 percentile levels and the 64-bin histogram over all finite values. p99.9 is already among the levels, so the new ceiling needs no new level.
   - (b) Add a second percentile set over **content positions only**, together with the rule or list of excluded positions, and use it for the default scale. Reason: in layer 11, the template lowers p99.9 by up to 74%.
   - (c) Add the **position and unit index of the layer max**, so the legend can say where the ceiling would have come from, e.g. "max 334 at position 1 (`<start_of_turn>`)". This is a location, not a label.
   - (d) Define the shared cross-layer scale as the same percentiles pooled over all layers' content positions.
   - (e) No near-zero fraction or recurrence statistics in v1. They are analysis outputs, not rendering inputs.

### Follow-ups for Milestone 3

Items a–c were done in Milestone 3 (`.natlas` v1); d is still open (see below); e is for the browser port in Milestone 4.

- [x] (a) `to_unit` ceiling moved from max to p99.9 over content positions, with tests, when `stats.json` was written.
- [x] (b) Add a template/content `role` to `tokens.json` at capture time. Content-position statistics need it.
- [x] (c) Write activation chunks incrementally to bound memory (spec §9).
- [ ] (d) Resolve and pin the model revision. The M3 code reads `config._commit_hash`, but it is still `null` in real Gemma captures (transformers 5.x does not set it); resolve it from the Hub snapshot instead.
- (e) The browser port must mirror the percentile transform's (0,0) anchor and handle NaN in `token_rms`.

## Gallery implications

A float16 recording costs 26 × 6,912 × 2 bytes = **351 KiB per recorded position**:

| Recording | Positions | Size |
|---|---|---|
| arithmetic | 30 | 10.3 MiB |
| repeat | 33 | 11.3 MiB |
| haiku | 38 | 13.0 MiB |
| capital | 42 | 14.4 MiB |
| chitchat | 79 | 27.1 MiB |
| translate | 83 | 28.5 MiB |
| code | 85 | 29.1 MiB |
| refusal | 92 | 31.5 MiB |
| word-problem | 99 | 33.9 MiB |
| long-context | 203 | 69.6 MiB |
| **Suite total** | | **268.7 MiB** |

- At the 256-token limit, a recording reaches about 87 MiB. MLP intermediates only would put the per-recording budget for this model at roughly 10–90 MiB, before tile pyramids. A 2×2 max pyramid adds about one third.
- Compression does not help. gzip shrinks the arithmetic layers by only 5.6% (10.79 MB → 10.19 MB), and zstd -19 does about the same. Float16 activations are close to incompressible, so size has to come from recording less, not from packing.
- Consequences for hosting:
  - A gallery of about 10 short recordings is roughly 0.3 GB, within reach of a free static host.
  - The site must load lazily per layer, which is already the spec's plan. One layer across all positions of a 100-token recording is about 1.3 MiB, which fits the 1–4 MiB chunk target.
  - Long recordings, such as long-context, are the expensive ones. Prefer short answers, or record the prompt part with fewer generated tokens.
- The four template positions are identical in every recording, about 1.4 MiB each time. Storing them once could be an optimisation, but deduplication is not proposed for v1.

## Limitations

- One small model: Gemma 3 1B instruction-tuned, with an unpinned revision. Larger or different models may have different depth profiles, different template outliers, or none.
- 10 prompts, all English except one French answer, and all in the chat template. Percentiles are per recording, so they describe these 10 recordings, not the model in general.
- Greedy decoding, CPU, float32 compute, eager attention. Other backends or dtypes can change exact values, and outlier values in particular.
- Only the MLP intermediate tensor is recorded. Residual stream and attention were not examined.
- The transform comparison uses one focus layer per figure, plus numbers over all layers. The p99.9-ceiling variant was checked by eye from a scratch rendering only, and is not among the committed figures.
- Magnitudes are not importance. A large activation can be cancelled downstream, and a small one can matter. Nothing here identifies what any unit or token "does".
