# Mapping bench and parts layout: design (M9)

**Date:** 2026-12-17. **Builds on:** M7 brain view and M8 brain shape. The user reviewed and approved the plan on 2026-12-17.

## Intent

- **What the user asked for:** automatically determine the "parts of the brain" from inputs and what lights up.
- **How it works:**
  - A fixed, varied probe set runs through a model.
  - Neurons that light up together across the same inputs are clustered into **parts**.
  - Each part is named afterwards from the inputs that light it most.
  - The brain view's regions *are* the discovered parts.
- **Why:** to make the brain view a map you can learn from, instead of a decorative cloud.

## Decisions made by the user

1. **Parts fully replace blocks as the brain's regions.**
   - The block survives only as information: in the hover card and inspector, and through a "show block" filter.
   - A recording with no map falls back to the M8 block-band layout.
2. **One mapping bench.**
   - Maps for the shipped models are pre-run and published with the recordings.
   - The local lab runs the same bench on demand on the user's own models.
3. **Part names are reviewed before they ship.**
   - Shipped maps: the user approves or edits the names before publishing.
   - In the lab: the run ends on a review screen. Names nobody has reviewed show as `auto: …`.

## Goals

- **Deterministic map building:** the same model, probe set and settings always give the same map. Every random step is seeded.
- **Laptop-sized:** it runs on a CPU-only, 13 GB RAM machine for Gemma 3 1B (26 × 6912 neurons, about 400 probes) in under about 30 minutes.
- **The viewer only displays.** It never runs a model and never clusters.

## Non-goals

- Parts for other component kinds. MLP neurons only, as recorded today.
- Causal claims, or "this part does X".
- Editing the clustering in the viewer.
- Server-side hosting. Maps for the shipped models are static release assets.

## Anti-goals

- Any copy that implies function. Labels read `Fires most on: …`, and the hover card always shows the probe count.
- A map silently applied to a model it wasn't made for. A map is matched on model id, revision and per-layer widths. On a mismatch the layout falls back to blocks, with a visible note.

## The bench (Python)

### Probe set

- File: `python/probes/mapping-v1.json`, a list of `{id, tags[], prompt}`.
- About 400 short prompts, one to two sentences each.
- They cover at least these tags, about 40 prompts each with varied wording:
  - arithmetic
  - code
  - geography
  - french
  - spanish
  - emotion
  - dates-time
  - lists-formatting
  - science
  - dialogue
  - names-people
- Tags are used **only** to name parts. They never shape the clusters.

### Profiles

- **Prefill only, no generation:**
  - Each prompt is rendered with the model's chat template, exactly as the capture command does today.
  - Only **content** tokens count, decided by `prompt_token_roles`.
- **Per neuron, per prompt:** the value is the mean of the top 3 values of `|v|` over the prompt's content tokens, or the mean over all of them if there are fewer than 3. That makes a matrix `P[neuron, prompt]` in float32. For Gemma that is about 180k × 400, roughly 290 MB.
  - Stream it into a `numpy.memmap` in the run directory.
- **Per neuron, per token:** keep only what token-level naming needs, which is the top 20 (prompt, token) pairs by `|v|`. Store their ids, not the matrix.

### Clustering

- **Normalise:**
  - `x = log1p(P / p50_layer)`, where `p50_layer` is the layer's median of `P`;
  - then z-score each neuron across prompts.
  - A neuron whose standard deviation is below 1e-6 is marked `flat` and goes into one "Quiet" part.
- **Reduce and cluster:**
  - Reduce to 32 dimensions with PCA (randomised SVD, seeded).
  - Run k-means for each k in {12, 16, 20, 24}, with k-means++ initialisation, seed 0, and 3 restarts. Use numpy only, with no scikit-learn dependency.
- **Choosing k (stability check):**
  - For each k, re-cluster on 2 bootstrap halves of the prompts.
  - Score agreement with the adjusted Rand index on a 20k-neuron sample.
  - Pick the largest k whose mean ARI is ≥ 0.6. If none reaches it, pick the k with the best ARI.
- **Confidence:** a per-neuron confidence of `1 / (1 + d_own / d_second)` is stored.

### Part statistics

For each part, store:
- size;
- block histogram;
- the mean response per prompt, with its top 8 prompts;
- the tag lift: the mean z of the prompts carrying a tag minus the overall mean, for each tag;
- top 12 tokens: the token strings that most often appear in members' top (prompt, token) pairs.

### Auto names

- If the top tag's lift is ≥ 0.5 and is at least 1.5× the second tag's lift, the name is the top tag's phrase, for example `arithmetic → "numbers and arithmetic"`. There is a phrase table per tag.
- If two tags each have lift ≥ 0.5, the name joins them: `"A + B"`.
- Otherwise the name is `tokens: 'x', 'y', 'z'` from the top tokens.
- The Quiet part is always named `Quiet`.

### Part layout coordinates

- Within each part, neurons get 2D coordinates.
- Take the top two principal components of their reduced profiles, rank-mapped to the unit disc. This is the M7 `rankToDisc` method, ported to Python with a test for parity.

### Map file: `<model-slug>.map.json` (schema in `packages/trace-schema`)

```
{ "format": "natlas-map", "version": 1,
  "model": {"id","revision","kind":"mlp","widths":[...]},
  "probe_set": {"id":"mapping-v1","sha256","count"},
  "settings": {"k","seed","ari","topk":3},
  "parts": [{"id":0,"auto_name","name":null|string,"reviewed":bool,
             "size","blocks":[counts],"tag_lift":{tag:x},
             "top_prompts":[{"id","prompt","score"}],"top_tokens":[str]}],
  "neurons": {"part":"<base64 uint8>", "uv":"<base64 int16 pairs, /32767>",
              "confidence":"<base64 uint8, /255>"} }
```

- Neurons are listed in point order, layer then index.
- A null-width layer contributes nothing.
- The file is about 1.5 MB for Gemma.

### CLI

`neural-atlas map --model ID [--revision R] [--probes PATH] [--out FILE] [--k-list 12,16,20,24]`
- Prints progress.
- Resumable: profiles already captured are reused from the run directory.
- Writes the map with `reviewed: false` on every part.

`neural-atlas map-names FILE`
- Prints each part's auto name, top prompts, top tokens and tag lift, so the names can be reviewed.

`neural-atlas map-names FILE --set ID=NAME … --approve-all`
- Writes the names and sets `reviewed`.

## The lab

- Model detail gets a **Map this model** action, next to capture.
- Preflight shows the estimated time and disk use: the profile memmap plus the model.
- It is a job like a capture:
  - progress arrives over SSE, as `probes 37/400`, then `clustering k=16`, then `naming`;
  - it can be cancelled;
  - one job runs at a time, shared with capture as the existing `Busy` rule.
- When it finishes, the lab shows the **review screen**:
  - one row per part, with its auto name in an editable field, its top prompts, top tokens and size;
  - **Approve all** and **Save** buttons.
- The map is saved to the lab's recordings directory as `<model-slug>.map.json`.
- Recordings opened from the lab load the matching map automatically.
- If the user leaves without reviewing, the map is still saved, and its parts show `auto: <name>`.

## The viewer

### Finding a map

- `examples/index.json` entries gain an optional `map` field holding a file name. The Pages workflow fetches and verifies it like the recordings, with the sha256 listed in the release manifest.
- The lab supplies maps through its API.
- A **Load map…** control in the Brain view accepts a local `.map.json`.
- Every map is validated against the schema and then matched against the recording (model id, revision, widths).
- On a mismatch, the status reads `This map was made for a different model; showing blocks.`

### Parts layout

When a map applies:
- Parts tile the cerebrum shell as patches, in place of block bands. This uses a squarified treemap on the shell's (around, along) parameter rectangle, with patch area proportional to part size.
- The same 15% grooves as M8 separate the patches.
- Parts whose block histogram is centred in the last 12% of blocks go to the cerebellum, if there are any. Otherwise the cerebellum takes the smallest parts.
- The Quiet part takes the brainstem-adjacent underside.
- Inside a patch, each neuron sits at its map `uv`.

### Highlighting

Highlighting generalises M8's band highlight to **groups**:
- The renderer holds a per-point group id and highlights one group.
- With a map, groups are parts. With the "show block" filter on, groups are blocks.

### UI in Brain when a map applies

- **Part labels** use the existing label component, with patch-centre anchors and stride/clash rules. The text is the part name, or `auto: <name>` if the part is unreviewed.
- **Hovering a neuron** adds `Part: <name>` and `Block NN` to the hover card.
- **Hovering a part label** highlights the part, and a tooltip lists:
  - its size;
  - its top blocks;
  - its top 3 prompts;
  - `Fires most on: <top tags>`;
  - `From N probe prompts`.
- **Clicking a part label** opens a side list of the part's 20 most confident neurons. Each opens in Neurons.
- A **Show block** select (`All blocks` / `Block NN`) highlights that block's neurons wherever they sit.
- A **Parts active now** panel ranks the top 5 parts by the mean transformed value of their members at the current token. The worker computes this with a new RPC: `getPartActivity({kind, position, transform, partOf}) → Float32Array[k]`.

### Inspector

For a selected neuron, the inspector shows `Part: <name> (confidence 0.82)`.

### Copy and docs

The Brain caption, when a map applies, is:

`Illustrative shape. Regions are groups of neurons that fired together on ${N} probe prompts; names are guesses from those prompts. Brightness is the value at the selected token.`

A new docs page, **Parts and mapping**, explains:
- co-activation clustering;
- what the names do and do not mean;
- how to map your own model in the lab;
- the probe set, with a link to the file.

## Shipping the Gemma map

1. Run `neural-atlas map` for `google/gemma-3-1b-it` at the revision of the shipped recordings.
2. Send the user the `map-names` output to review. This is a stop point that needs their input.
3. Apply their names.
4. Add the map to the `recordings-v1` release assets, with its checksum, and the `map` field to `index.json`.
5. Deploy only after the user approves the names.

## Left to the builder

- Treemap details and patch shapes on the shell.
- The phrase table wording.
- The probe prompts themselves, which must meet the tag coverage above.
- Exact progress event shapes, following the existing job events.

## Builder questions settled (my calls)

- **Quiet part.** It is in addition to k, so a map has at most 25 part ids and they fit in uint8.
- **`getPartActivity`.** Its `partOf` is the map's per-point `Uint8Array` of part ids.
- **Top-token strings.** They are stored in the map as strings. The bench recovers them by re-tokenising the probe prompts.
- **`Fires most on:`.** It lists the tags with lift ≥ 0.5, at most 3. If no tag qualifies, it shows the top tokens instead.
- **Stop points.**
  - The user reviews the part names.
  - Publishing to the release and deploying happen only after that approval.
