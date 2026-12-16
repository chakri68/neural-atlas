# Glossary

**Activation.** A number a part of the model produces while processing a token. Neural Atlas shows recorded activations only.

**Token.** A piece of text the model reads or writes, often a word or part of one. Spaces and line breaks show as `␣` and `⏎` in the viewer, and other control characters as `·`.

**Position.** A token's place in the sequence, counting from 0 and including template and special tokens. One timeline step is one position.

**Prefill.** The model reading your prompt in one pass. The timeline calls this "Reading your prompt".

**Decode.** The model producing its answer one token at a time. The timeline calls this "Generating".

**MLP.** The feed-forward part of each block. The atlas shows the wide layer of numbers just before its final projection (`down_proj`), called MLP neurons.

**Block (layer).** One repeated unit of the model. "Block 03" is the fourth block, counting from block 00.

**RMS.** Root mean square: the square root of the average of the squared values. It gives the overall size of a token's neurons in one number, and is what an overview cell shows.

**Percentile.** The value below which a given share of the numbers fall. p50 is the median and p99.9 is larger than 99.9% of values.

**Symlog.** A colour curve that is close to linear near zero and logarithmic for large values, so typical values and rare large ones both stay visible.

**Not recorded.** No value exists for that cell, for example the final emitted token.

**Non-finite.** A recorded value that is NaN or infinite.
