"""Bounded-memory activation chunk files (safetensors) written while a capture runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

CHUNK_TARGET_BYTES = 4 * 1024 * 1024


def positions_per_chunk(width: int, bytes_per_value: int) -> int:
    return max(1, CHUNK_TARGET_BYTES // (width * bytes_per_value))


@dataclass
class ChunkInfo:
    kind: str
    layer: int
    entry: str
    position_start: int
    position_end: int  # exclusive
    shape: tuple[int, int]
    dtype: str
    path: Path


class ChunkSink:
    """Buffers at most one chunk of positions per layer and writes full chunks as they fill."""

    def __init__(
        self,
        directory: Path,
        widths: dict[int, int],
        storage_dtype: torch.dtype,
        kind: str = "mlp.intermediate",
    ):
        self.directory = Path(directory)
        self.widths = dict(widths)
        self.storage_dtype = storage_dtype
        self.kind = kind
        self._bytes = torch.empty(0, dtype=storage_dtype).element_size()
        self._pending: dict[int, list[torch.Tensor]] = {layer: [] for layer in widths}
        self._pending_n: dict[int, int] = dict.fromkeys(widths, 0)
        self._next_pos: dict[int, int] = dict.fromkeys(widths, 0)
        self._flushed_to: dict[int, int] = dict.fromkeys(widths, 0)
        self._infos: dict[int, list[ChunkInfo]] = {layer: [] for layer in widths}

    def append(self, layer: int, positions: list[int], values: torch.Tensor) -> None:
        width = self.widths[layer]
        if values.dim() != 2 or values.shape[0] != len(positions) or values.shape[1] != width:
            raise ValueError(
                f"layer {layer}: expected [{len(positions)}, {width}], got {tuple(values.shape)}"
            )
        if not positions:
            return
        if positions != list(range(self._next_pos[layer], self._next_pos[layer] + len(positions))):
            raise ValueError(
                f"layer {layer}: positions are not contiguous with the {self._next_pos[layer]} "
                "already held"
            )
        self._next_pos[layer] += len(positions)
        self._pending[layer].append(values.detach().to(self.storage_dtype).clone())
        self._pending_n[layer] += len(positions)
        per = positions_per_chunk(width, self._bytes)
        while self._pending_n[layer] >= per:
            self._flush(layer, per)

    def _flush(self, layer: int, n: int) -> None:
        data = torch.cat(self._pending[layer], dim=0)
        head, rest = data[:n].contiguous(), data[n:]
        self._pending[layer] = [rest.clone()] if rest.shape[0] else []
        self._pending_n[layer] = rest.shape[0]
        index = len(self._infos[layer])
        entry = f"tensors/mlp/layer_{layer:03d}/chunk_{index:03d}.safetensors"
        path = self.directory / entry
        path.parent.mkdir(parents=True, exist_ok=True)
        start = self._flushed_to[layer]
        save_file(
            {"values": head},
            str(path),
            metadata={"kind": self.kind, "layer": str(layer), "position_start": str(start)},
        )
        self._flushed_to[layer] = start + n
        self._infos[layer].append(
            ChunkInfo(
                kind=self.kind,
                layer=layer,
                entry=entry,
                position_start=start,
                position_end=start + n,
                shape=(n, self.widths[layer]),
                dtype=str(self.storage_dtype).removeprefix("torch."),
                path=path,
            )
        )

    def close(self) -> list[ChunkInfo]:
        for layer in self.widths:
            if self._pending_n[layer]:
                self._flush(layer, self._pending_n[layer])
        return [c for layer in sorted(self._infos) for c in self._infos[layer]]


def read_layer(chunks: list[ChunkInfo], layer: int) -> torch.Tensor:
    parts = sorted((c for c in chunks if c.layer == layer), key=lambda c: c.position_start)
    if not parts:
        raise ValueError(f"no chunks for layer {layer}")
    return torch.cat([load_file(str(c.path))["values"] for c in parts], dim=0)
