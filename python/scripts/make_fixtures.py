"""Write the committed `.natlas` fixtures from a seeded tiny random Gemma.

Run from `python/`:  uv run python scripts/make_fixtures.py --out ../examples/fixtures --deterministic
All fixtures are synthetic (random weights); they exercise the format, not model behaviour.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import torch
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from neural_atlas.adapters.gated_mlp import GatedMLPAdapter
from neural_atlas.capture.generate import run_capture
from neural_atlas.natlas.chunks import ChunkSink
from neural_atlas.natlas.reader import open_natlas
from neural_atlas.natlas.testing import edit_json, edit_safetensors_header, rewrite_archive
from neural_atlas.natlas.writer import write_natlas

PROMPT = [2, 17, 33, 5, 61, 8, 44, 12, 9, 70]
ROLES = ["special", "template", "template", *["content"] * 7]
TRACE_ID = "00000000-0000-4000-8000-000000000001"
CREATED_AT = "2026-01-01T00:00:00+00:00"
METADATA = {
    "provenance": "synthetic",
    "model": {
        "architecture": "gemma3_text",
        "family": "gemma",
        "checkpoint": "tiny-random-gemma3",
        "revision": None,
        "num_layers": 3,
        "hidden_size": 32,
        "intermediate_size": 48,
        "vocab_size": 97,
    },
    "runtime": {
        "name": "pytorch",
        "torch_version": "fixture",
        "transformers_version": "fixture",
        "python": "fixture",
        "device": "cpu",
        "compute_dtype": "float32",
        "attention_backend": "eager",
    },
    "capture": {"max_new_tokens": 4, "chat_template": False},
    "text": {"prompt": "synthetic token ids", "answer": "synthetic"},
}


def tiny_gemma() -> Gemma3ForCausalLM:
    torch.manual_seed(0)
    cfg = Gemma3TextConfig(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=256,
        sliding_window=8,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = "eager"
    model = Gemma3ForCausalLM(cfg).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(20.0)
    return model


def _chunk(z: zipfile.ZipFile) -> str:
    return next(n for n in z.namelist() if n.endswith(".safetensors"))


def make(out: Path, deterministic: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model = tiny_gemma()
    points = GatedMLPAdapter().capture_points(model)
    work = Path(tempfile.mkdtemp(prefix="natlas-fixture-"))
    try:
        sink = ChunkSink(work / "chunks", {p.layer: p.width for p in points}, torch.float16)
        result = run_capture(
            model,
            PROMPT,
            points,
            max_new_tokens=4,
            storage_dtype=torch.float16,
            prompt_roles=ROLES,
            special_ids={2},
            sink=sink,
        )
        kw = {"trace_id": TRACE_ID, "created_at": CREATED_AT} if deterministic else {}
        valid = out / "tiny-valid.natlas"
        valid.unlink(missing_ok=True)
        write_natlas(result, valid, METADATA, **kw)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    with zipfile.ZipFile(valid) as z:
        chunk = _chunk(z)
        chunk_bytes = z.read(chunk)
        manifest = z.read("manifest.json")

    flipped = bytearray(chunk_bytes)
    flipped[-1] ^= 0xFF

    def bump(h):
        h["values"]["shape"][1] += 1

    variants = {
        "tiny-bad-checksum.natlas": {
            "replace": {chunk: bytes(flipped)},
            "recompute_checksums": False,
        },
        "tiny-bad-path.natlas": {"add": [("../evil", b"x")]},
        "tiny-bad-version.natlas": {
            "replace": {
                "manifest.json": edit_json(manifest, lambda o: o.update(schema_version="2.0.0"))
            }
        },
        "tiny-bad-shape.natlas": {"replace": {chunk: edit_safetensors_header(chunk_bytes, bump)}},
    }
    for name, kwargs in variants.items():
        dst = out / name
        dst.unlink(missing_ok=True)
        rewrite_archive(valid, dst, **kwargs)

    arc = open_natlas(valid)
    layer0 = arc.layer(0)[:3, :8].float().tolist()
    s0 = arc.stats["kinds"]["mlp.intermediate"]["layers"][0]
    expected = {
        "note": "Synthetic fixture. layer0_values are float16-stored values widened to float.",
        "layer0_values": layer0,
        "tokens": arc.tokens,
        "stats_headline": {
            "pct_levels": arc.stats["pct_levels"],
            "layer0_percentiles_all": s0["percentiles_all"],
            "layer0_percentiles_content": s0["percentiles_content"],
            "layer0_count_all": s0["count_all"],
            "layer0_count_content": s0["count_content"],
            "layer0_max": s0["max"],
        },
    }
    (out / "expected.json").write_text(
        json.dumps(expected, indent=1, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--deterministic", action="store_true", help="fix trace_id and created_at (reproducible)"
    )
    args = ap.parse_args(argv)
    make(args.out, args.deterministic)
    for p in sorted(args.out.iterdir()):
        print(f"{p.name}  {p.stat().st_size / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
