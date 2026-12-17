# Reading the atlas

## Overview and units views

A recording opens on the **overview**. Press **O** (or use the toggle in the top bar) to switch to the **units** view and back.

- **Overview.** One row per block (layer), one column per token. Each cell is the RMS (root mean square) of that block's MLP neurons at that token, so it summarises thousands of numbers as one. Each row is coloured on its own scale.
- **Units.** Blocks are stacked top to bottom, block 0 at the top. Each block is a grid of its MLP neurons. The first generated token is selected when a recording opens. The grids show the values at the selected token. Use the timeline to move to another token.

### Zoom and pooling

When you zoom out, cells become too small to draw one by one. The viewer then groups 2×2 neighbouring cells into one, repeatedly, until each drawn cell is large enough to see. A grouped cell shows the **largest absolute value** among the cells it covers, with that cell's sign. If any value in the group is non-finite, the grouped cell is drawn as non-finite. Zoom in and every neuron gets its own cell again.

### Index order means nothing

Within a block the grid is filled row by row, 128 neurons per row, so neuron `i` sits in column `i mod 128` and row `⌊i/128⌋`. Neurons can be reordered without changing the model, so a bright "region" in the grid is a coincidence of numbering. Real structure shows up across blocks, across tokens, and in a few outlier neurons. This is why the overview is the first view.

### Motion

Motion follows your system's reduce-motion setting. Panels, the notice, screens and the view switch ease in and out over a fraction of a second, and change at once when reduce-motion is on. When you step to another token, the previous token's colours can show for a split second (about a tenth of a second) while the next one loads.

## Colour scales

The legend chip names the scale in use, for example `Scale: per layer · symlog c = p50 0.0024, top = p99.9 0.028`. Hover or select a neuron and the inspector shows its exact recorded value whatever the colour.

Activations have heavy tails. A few values are hundreds or even a thousand times larger than typical ones. On a straight linear scale almost every cell would look black. The viewer offers three **transforms**:

- **symlog** (default): a logarithmic curve, gentle near zero and compressing the tail. Its parameter `c` is the layer's median (p50), and the top of the scale is the layer's 99.9th percentile (p99.9). Larger values are drawn at full brightness.
- **linear**: brightness proportional to the absolute value, reaching full at p99.
- **percentile**: colour by rank within the layer. It hides how big the differences are, so it is the least informative choice.

The default is symlog because it is the only one that keeps both the typical values and the long tail in order. On the Gemma 3 1B captures that guided this choice, the largest value in a layer was up to about 1,000 times its p99. Putting the top at p99.9 stops a few template-token outliers from squashing everything else.

The scale is **per layer**. Typical magnitudes differ by around 10× from early to late blocks, so one shared scale would show mostly depth banding. **Compare layers** switches to one shared scale across all layers of the same tensor kind, and the legend says "shared". The scale is computed from content tokens only, so template and special tokens do not set it.

The metric menu offers **|value|** (default) and **signed value**. Signed uses a second palette: black at zero, amber for positive values and a neutral warm grey for negative ones. Brightness rises with the size of the value on both sides, and only the hue shows the sign.

### Template tokens

Chat-template and special tokens (such as `<start_of_turn>`) are the same in every recording and often have the largest values. In the overview they are dimmed to 35% and left out of the row scale. **Show template tokens at full strength** restores them. They stay selectable and the inspector shows their raw values. Which tokens count as template comes from each token's role in the recording, not from matching text.

## Cell states

- **Hatched, "Not recorded".** No value exists: the last emitted token, or a tensor that was not captured. It is never shown as zero.
- **Orange cell with ✕ (non-finite).** The recorded value was NaN or infinite. The inspector says so instead of printing a number.
- **Empty (transparent).** When a block's width is not a multiple of 128, the last row stops early. The cells after the last neuron are empty, not missing data. They cannot be hovered or selected.

## The inspector

The inspector on the right shows:

- the selected block and neuron, and the module the value feeds into;
- the token at the selected position and the token it predicted;
- the exact recorded value and its storage precision, or "Not recorded";
- the **rank in layer** of that value among the layer's values at this token;
- a history of the neuron's |value| over all tokens, and a **Go to peak** button;
- the measurement: metric, the active scale, how many tokens are covered, and the stored versus compute precision.

## Bright does not mean important

A bright cell means a large recorded number. It is not evidence that the neuron caused or explains the output. See [How it works](#/docs/how-it-works).

## Technical detail

- Overview cell = `token_rms` from `stats.json` for the block and position. A null RMS is drawn as non-finite. Each row uses symlog with `c` = the median and the top = the maximum of that row's RMS over content positions.
- Units view: scale statistics come from `percentiles_content` (content positions only), or `percentiles_all` when that is null. Compare layers uses `shared_content_percentiles`.
- Transforms, with `x` the absolute value:
  - linear: `min(x / p99, 1)`;
  - symlog: `log1p(x / c) / log1p(top / c)`, clipped to [0, 1], where `c` = p50 and top = p99.9 (max if p99.9 ≤ 0);
  - percentile: piecewise-linear interpolation through p1, p5, p25, p50, p75, p95, p99, p99.9 and max.
  - A zero scale gives 0. These match the Python analysis code exactly.
- Pooling is applied repeatedly with a 3 px minimum cell size and some hysteresis, so the level does not flicker while zooming.
- Colour ramps: |value| runs black, dark brown, amber to pale yellow; signed negatives run black to light warm grey.
