# File format

A `.natlas` file is a ZIP archive whose entries are stored without compression. It is designed so a viewer can check it before trusting it.

## Entries

| Entry                             | Contents                                                                                                 |
| --------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `manifest.json`                   | format version, trace id, status, provenance, model, runtime and capture summary, prompt and answer text |
| `model.json`                      | the captured components: kind, layer, width, module path, hook and meaning                               |
| `tokens.json`                     | each token: position, id, text piece, phase, role and whether it was recorded                            |
| `events.json`                     | the forward-pass events that produced the recording                                                      |
| `tensors/index.json`              | an index of the tensor chunks: kind, layer, entry, position range, shape, dtype                          |
| `tensors/…/chunk_NNN.safetensors` | the recorded values, in chunks of about 4 MiB                                                            |
| `stats.json`                      | percentiles, per-token RMS and layer maximums used by the colour scales                                  |
| `checksums.json`                  | the SHA-256 of every other entry                                                                         |

Each JSON entry has a JSON Schema in `packages/trace-schema/schema/`. The schemas are the shared contract between the Python writer and this viewer. The format version is `schema_version` 1.x, and a viewer refuses a newer major version.

## Limits

The viewer applies the same limits as the Python validator, listed under [Recordings](#/docs/recordings). One more is specific to the browser: the viewer reads a single file inside a recording only up to 1 GiB, because it hashes each entry in memory. Recordings store activations in chunks of about 4 MiB, so this never affects normal files.

## Technical detail

- Schemas use JSON Schema draft 2020-12 and set `additionalProperties: false`. Arrays and strings have size caps so untrusted files cost bounded work to validate.
- `stats.json` holds two percentile sets per layer, one over all finite values and one over content positions only, plus `shared_content_percentiles` pooled over all layers of a kind.
- Check or summarise a file from the command line with `neural-atlas validate` and `neural-atlas inspect`. See [Local model lab](#/docs/local-lab).
