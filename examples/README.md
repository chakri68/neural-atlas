# Examples

`fixtures/` holds small **synthetic** `.natlas` archives (`provenance: "synthetic"`). They come from a seeded, randomly initialised tiny Gemma 3 (3 layers, 48 MLP units), not from a real model, so they exercise the format and say nothing about model behaviour. Each file is under 200 KB.

| File | Purpose |
|---|---|
| `tiny-valid.natlas` | Valid archive; must validate with no problems |
| `tiny-bad-checksum.natlas` | One byte of a chunk flipped; checksum mismatch |
| `tiny-bad-path.natlas` | Contains an entry named `../evil`; unsafe path |
| `tiny-bad-version.natlas` | `schema_version` is `2.0.0`; unsupported major version |
| `tiny-bad-shape.natlas` | Safetensors header shape disagrees with `tensors/index.json` (checksums are correct) |
| `expected.json` | Layer 0 values (first 3 positions x first 8 units), the token list and a stats headline, for cross-language reader tests |

Regenerate from `python/` (output is byte-identical with `--deterministic`):

```
uv run python scripts/make_fixtures.py --out ../examples/fixtures --deterministic
```

`python/tests/test_fixtures.py` checks that the committed files match a fresh run.
