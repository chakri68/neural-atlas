# How it works

Neural Atlas shows what happened inside a small language model while it read a prompt and wrote an answer. It shows recorded numbers. It does not explain them.

## Reading your prompt and generating

A language model works in two phases.

1. **Reading your prompt** (prefill). The model reads all the prompt tokens in one pass and predicts the first token of its answer.
2. **Generating** (decode). The model then adds one new token at a time. Each new token is fed back in so the model can predict the next one.

The timeline at the bottom of the atlas follows this order. **One step on the timeline is one token position.** The prompt tokens come first, then one step for each generated token.

The numbers recorded at a token belong to the moment the model processed that token as input, and they help it predict the _next_ token. The inspector therefore shows the token and the token it predicted.

The last token the model emits is never fed back through the model, so nothing was computed for it. It appears hatched and is labelled **Not recorded**. This is how the model works, not a gap in the recording. Neural Atlas never fills it with a made-up value.

## What an MLP neuron is here

Each block of the model has an MLP (a small feed-forward network). Inside it, a wide layer of numbers sits just before the final projection back to the model's working width. In this atlas, an **MLP neuron** is one of those numbers: one entry of the vector that goes into `down_proj`.

In Gemma-style models this vector is `act(gate) · up`, the element-wise product of an activated gate projection and an up projection. It is not the same as either projection alone. The recording stores it as `mlp.intermediate`.

Each block has thousands of these numbers per token. The atlas draws one cell per number.

## Bright is not the same as important

> A bright cell means the neuron produced a large number for this token. It does not mean that neuron caused the answer.

Showing that a neuron matters needs experiments, such as switching it off and watching the output change. Neural Atlas does not run those. It shows recorded activations, not explanations or causes. Neuron names such as "the maths neuron" are not claimed anywhere in the viewer.

## Technical detail

- `token_position` is the zero-based position in the actual tokenised input, including template and special tokens.
- Prompt positions are all produced by a single prefill forward event. Each generated token that is fed back adds one decode event with one query position.
- The activations at a position are computed while that position is an input. The final emitted token never becomes an input, so the recording marks its token as not recorded and the viewer shows it that way.
- The recorded tensor is the input to the module at `down_proj`, found by its module path in `model.json`. The stored precision (for example float16) can differ from the compute precision of the original run. The inspector shows both.
- Playback is replay of stored steps. Nothing is re-run and the viewer never runs a model.

See [Reading the atlas](#/docs/reading-the-atlas) for how the cells are coloured.
