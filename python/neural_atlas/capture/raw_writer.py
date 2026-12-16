"""Write a capture to a plain directory ("raw capture v0").

This is the Milestone 1/2 working format used for exploration. The portable `.natlas`
archive (spec §8) is built from it in Milestone 3, after the visualisation findings.

Layout:
  manifest.json
  tokens.json
  events.json
  mlp/layer_000.safetensors   # "values": [n_positions, width], "positions": int64 [n_positions]
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from .generate import CaptureResult

RAW_FORMAT = "neural-atlas-raw-capture/0"


def write_raw_capture(result: CaptureResult, out_dir: Path, metadata: dict[str, Any]) -> Path:
    """Write atomically: build in a sibling temp dir, then rename into place."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.", dir=out_dir.parent))
    try:
        (tmp / "mlp").mkdir()
        layers = []
        for p in result.points:
            vals = result.activations[p.layer].contiguous()
            name = f"mlp/layer_{p.layer:03d}.safetensors"
            save_file(
                {"values": vals, "positions": torch.tensor(result.positions, dtype=torch.int64)},
                str(tmp / name),
            )
            layers.append({**p.describe(), "file": name, **result.layer_stats[p.layer]})
        manifest = {
            "format": RAW_FORMAT,
            "status": "complete",
            "stop_reason": result.stop_reason,
            "storage_dtype": str(next(iter(result.activations.values())).dtype).removeprefix(
                "torch."
            ),
            "num_tokens": len(result.tokens),
            "num_recorded_positions": len(result.positions),
            "layers": layers,
            **metadata,
        }
        _dump(tmp / "manifest.json", manifest)
        _dump(tmp / "tokens.json", [asdict(t) for t in result.tokens])
        _dump(tmp / "events.json", [asdict(e) for e in result.events])
        os.rename(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out_dir


def read_raw_capture(path: Path) -> dict[str, Any]:
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("format") != RAW_FORMAT:
        raise ValueError(f"not a raw capture: {manifest.get('format')!r}")
    layers = {}
    for layer in manifest["layers"]:
        t = load_file(str(path / layer["file"]))
        layers[layer["layer"]] = t["values"]
    return {
        "manifest": manifest,
        "tokens": json.loads((path / "tokens.json").read_text()),
        "events": json.loads((path / "events.json").read_text()),
        "activations": layers,
    }


def _dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
