# trace-schema

JSON Schemas (draft 2020-12) for the entries of a `.natlas` archive. They are the single
source of truth shared by the Python writer/validator and the future TypeScript reader.

| Schema | Archive entry |
| --- | --- |
| `manifest.schema.json` | `manifest.json` |
| `model.schema.json` | `model.json` |
| `tokens.schema.json` | `tokens.json` |
| `events.schema.json` | `events.json` |
| `tensor-index.schema.json` | `tensors/index.json` |
| `stats.schema.json` | `stats.json` |
| `checksums.schema.json` | `checksums.json` |
| `natlas-map.schema.json` | a `<model-slug>.map.json` parts map (not an archive entry) |

`natlas-map` is the standalone parts map written by `neural-atlas map` (format `natlas-map`,
version 1). Its per-neuron arrays are base64 in point order (layer, then index): `part` uint8,
`uv` little-endian int16 pairs / 32767, `confidence` uint8 / 255. The schema caps the point
count at 8,388,608 through the string lengths; readers must still check the decoded lengths,
part ids and uv range against the header.

Every object schema sets `additionalProperties: false`. Format version: `schema_version` 1.x.

Arrays and strings carry `maxItems` / `maxLength` caps (for example at most 1,048,576 tokens,
4,096 layers per kind and 100,000 chunks) so a reader that validates with the schemas alone gets
bounded work on untrusted files. The caps sit well above real recordings.

`stats.json` `shared_content_percentiles` pools content-position |x| over all layers of a kind.
Its last value (max) is exact. The levels below max are exact when each layer has at most
1,000,000 finite content values, and otherwise estimated from a seeded uniform sample of
1,000,000 values per layer. `max.unit` is the unit (column) index of the layer max.
