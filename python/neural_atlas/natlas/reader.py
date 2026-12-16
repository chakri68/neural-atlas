"""Read a `.natlas` archive."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load as load_safetensors


@dataclass
class NatlasArchive:
    path: Path
    manifest: dict[str, Any]
    model: dict[str, Any]
    tokens: list[dict[str, Any]]
    events: list[dict[str, Any]]
    tensor_index: dict[str, Any]
    stats: dict[str, Any]

    def layer(self, layer: int, kind: str = "mlp.intermediate") -> torch.Tensor:
        """All recorded positions of one layer, `[n_recorded_positions, width]`."""
        parts = sorted(
            (c for c in self.tensor_index["chunks"] if c["layer"] == layer and c["kind"] == kind),
            key=lambda c: c["position_start"],
        )
        if not parts:
            raise ValueError(f"no chunks for layer {layer}")
        with zipfile.ZipFile(self.path) as z:
            tensors = [load_safetensors(z.read(c["entry"]))[c["tensor"]] for c in parts]
        return torch.cat(tensors, dim=0)


def open_natlas(path: Path) -> NatlasArchive:
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        files = manifest["files"]

        def load(entry: str) -> Any:
            return json.loads(z.read(entry))

        return NatlasArchive(
            path=path,
            manifest=manifest,
            model=load(files["model"]),
            tokens=load(files["tokens"]),
            events=load(files["events"]),
            tensor_index=load(files["tensors"]),
            stats=load(files["stats"]),
        )
