"""Observation hooks that copy activations out of a running model without changing it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Self

import torch

from ..adapters.base import CapturePoint
from ..natlas.chunks import ChunkSink

FP16_MAX = 65504.0


@dataclass
class LayerBuffer:
    positions: list[int] = field(default_factory=list)
    chunks: list[torch.Tensor] = field(default_factory=list)
    max_abs: float = 0.0
    nonfinite: int = 0


class ActivationRecorder:
    """Records the input of each capture point for every forward pass while attached.

    Use as a context manager; hooks are always removed on exit, including on error.
    Before each forward, call `begin_event(event_id, positions)` with the absolute token
    positions processed by that forward.
    """

    def __init__(
        self,
        points: list[CapturePoint],
        storage_dtype: torch.dtype = torch.float16,
        sink: ChunkSink | None = None,
    ):
        self.sink = sink
        self.points = points
        self.storage_dtype = storage_dtype
        self.buffers: dict[int, LayerBuffer] = {p.layer: LayerBuffer() for p in points}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._positions: list[int] | None = None

    def begin_event(self, positions: list[int]) -> None:
        self._positions = list(positions)

    def _make_hook(self, point: CapturePoint):
        def hook(module, args, kwargs):
            x = args[0] if args else kwargs["input"]
            if self._positions is None:
                raise RuntimeError("forward ran without begin_event()")
            if x.dim() != 3 or x.shape[0] != 1 or x.shape[-1] != point.width:
                raise RuntimeError(
                    f"layer {point.layer}: expected [1, q, {point.width}], got {tuple(x.shape)}"
                )
            if x.shape[1] != len(self._positions):
                raise RuntimeError(
                    f"layer {point.layer}: {x.shape[1]} query positions, expected "
                    f"{len(self._positions)}"
                )
            vals = x[0].detach().to(device="cpu", dtype=torch.float32)
            buf = self.buffers[point.layer]
            finite = torch.isfinite(vals)
            buf.nonfinite += int((~finite).sum())
            if finite.any():
                buf.max_abs = max(buf.max_abs, float(vals[finite].abs().max()))
            buf.positions.extend(self._positions)
            stored = vals.to(self.storage_dtype)
            if self.sink is not None:
                self.sink.append(point.layer, self._positions, stored)
            else:
                buf.chunks.append(stored.clone())
            # Observation only: returning nothing leaves the module's inputs unchanged.

        return hook

    def __enter__(self) -> Self:
        try:
            for p in self.points:
                if p.hook != "forward_pre":
                    raise ValueError(f"unsupported hook type {p.hook}")
                self._handles.append(
                    p.module.register_forward_pre_hook(self._make_hook(p), with_kwargs=True)
                )
        except BaseException:
            self.detach()
            raise
        return self

    def __exit__(self, *exc) -> None:
        self.detach()

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def layer_values(self, layer: int) -> tuple[list[int], torch.Tensor]:
        """Positions and a [n_positions, width] tensor for one layer, in recorded order."""
        if self.sink is not None:
            raise RuntimeError("layer_values is unavailable when streaming to a sink")
        buf = self.buffers[layer]
        width = next(p.width for p in self.points if p.layer == layer)
        if not buf.chunks:
            return [], torch.empty(0, width, dtype=self.storage_dtype)
        return list(buf.positions), torch.cat(buf.chunks, dim=0)

    def fp16_overflow(self, layer: int) -> bool:
        return self.storage_dtype == torch.float16 and self.buffers[layer].max_abs > FP16_MAX
