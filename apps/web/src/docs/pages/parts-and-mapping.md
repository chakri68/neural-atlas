# Parts and mapping

## What a part is

A part is a group of neurons that tended to switch on together across a set of probe prompts. A map is a small file that lists the parts of one model and says which part each neuron belongs to. Load a map in the Brain view and the shape is laid out by part instead of by block.

A part is a pattern in recorded numbers. It is not a brain area, and it is not a named function of the model.

## How a map is made

1. **Probe prompts.** The model reads 444 short prompts in English, French and Spanish, covering things like code, arithmetic, dates, names, emotion and lists. Each prompt carries tags such as `code` or `french`. The list is the file [`python/probes/mapping-v1.json`](https://github.com/chakri68/neural-atlas/blob/main/python/probes/mapping-v1.json).
2. **A profile per neuron.** For each prompt, the map records how strongly each neuron fired on the prompt's own words. Every neuron ends up with one row of numbers, one per prompt.
3. **Grouping.** Neurons with similar rows are put in the same part. The number of parts is chosen by splitting the prompts into two halves, grouping each half, and checking how much the two answers agree. The same model and settings always give the same map.
4. **Names.** Each part is named after the tags its prompts have in common, such as `code + arithmetic`. If no tag stands out, the name lists common words instead. Neurons that never fire are put in a part called Quiet.

## Names are guesses

A name only says which probe prompts the part fired on most. It does not say what the part does. Until a person has reviewed a name, its label reads `auto: <name>`. Reviewing means a person looked at the prompts and either kept or changed the name.

## Reading the Brain view with a map

- **Regions.** Each region is one part. Its neurons sit together, and a label names it. Hover or focus a label for the part's size, its top blocks and example prompts.
- **Fires most on.** In a part's tooltip, the tags its prompts share most, up to three. If no tag stands out, it shows common words instead. Below it, `From N probe prompts` says how many prompts the map was built from.
- **Parts active now.** A small panel listing the five parts with the highest average value at the selected token. It updates as you step through the timeline. Click a part in it to pin that part.
- **Part select.** The **Part** menu in the toolbar pins one part so it stays lit while the rest dim. Choose **All parts** to clear it.
- **Show block.** The **Show block** menu goes back to blocks for one chosen block. The block's neurons are highlighted, and hovering shows both the part and the block (`Part: <name>`, `Block NN`).
- **Inspector.** A selected neuron shows its part and a confidence, such as `Part: auto: code (confidence 0.82)`. Confidence is high when the neuron is much closer to its own part than to the next one.

## Load a map

In the Brain view, use **Load map…** and pick a `.map.json` file. A map only applies to the exact model it was made for, matched by model id, revision and layer widths. Any other map is ignored, and the viewer says `This map was made for a different model; showing blocks.` Recordings in the gallery load their map automatically when one is available.

## Map your own model

In the local lab, open **Map this model**, check the estimate, and start the job. You can cancel it. No map is saved; finished probes are kept so a later run picks up where it stopped. When it finishes, a review screen lets you rename parts before saving.

From the command line:

```
neural-atlas map --model path/to/model --out my-model.map.json
neural-atlas map-names my-model.map.json
neural-atlas map-names my-model.map.json --set 3="dates and time"
neural-atlas map-names my-model.map.json --approve-all
```

`map` can take a long time on a CPU: the shipped Gemma 3 1B map took about two hours. If it is stopped, run it again with the same `--run-dir` and it reuses the finished prompts. `map-names` lists the parts for review, `--set ID=NAME` renames one, and `--approve-all` marks every part as reviewed.

## Limits

- **Grouping is loose.** For the shipped Gemma map, grouping two halves of the prompts separately agrees only about 25% (ARI 0.25). Many neurons could have gone in another part.
- **Regions are illustrative.** Their shapes and positions come from the layout, not from the model.
- **Correlation, not function.** Parts show what fired together on 444 English, French and Spanish prompts. Other prompts or languages could group the same neurons differently. A part tagged `code` is not a code circuit.
- **Names are guesses.** See above.

## Technical detail

- The format is `natlas-map` version 1, described by a JSON Schema in `packages/trace-schema`. Part ids, per-neuron positions and confidences are stored as base64 arrays in point order (layer, then neuron index).
- A neuron's profile value on a prompt is the mean of its top 3 absolute values over the prompt's content tokens, from the prompt-reading pass only. Values are rescaled with `log1p(P / p50)` per block, then standardised per neuron. A neuron with almost no spread is flat and goes to Quiet.
- Grouping reduces the profiles to 32 dimensions, then runs k-means for k in 12, 16, 20 and 24 with three restarts. Stability is the adjusted Rand index (ARI) between two bootstrap halves of the prompts, on a 20,000-neuron sample. The largest k with a mean ARI of at least 0.6 is chosen, or the best ARI if none reaches it. Every random step is seeded.
- Confidence is `1 / (1 + d_own / d_second)`, from distances to the nearest and second-nearest part centres.
- The viewer never runs the model. Parts active now is computed in a worker from the recorded values.
