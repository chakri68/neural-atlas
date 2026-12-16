"""Explicit prefill/decode loop with activation capture (greedy decoding, batch size 1).

Semantics (spec §5): the activations at position p belong to the forward pass that predicts
the token at p + 1. The last emitted token is never fed back through the model, so it has no
recorded activations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from ..adapters.base import CapturePoint
from ..natlas.chunks import ChunkInfo, ChunkSink
from .recorder import ActivationRecorder


@dataclass
class TokenRecord:
    position: int
    token_id: int
    piece: str
    phase: str  # "prompt" | "generated"
    recorded: bool
    role: str = "content"  # "special" | "template" | "content" | "generated"


@dataclass
class ForwardEvent:
    event_id: int
    phase: str  # "prefill" | "decode"
    query_positions: list[int]
    predicted_position: int
    emitted_token_id: int
    top_k_ids: list[int]
    top_k_logits: list[float]


@dataclass
class CaptureResult:
    tokens: list[TokenRecord]
    events: list[ForwardEvent]
    points: list[CapturePoint]
    activations: dict[int, torch.Tensor]  # layer -> [n_recorded_positions, width]
    positions: list[int]  # recorded positions, same for every layer
    stop_reason: str  # "eos" | "max_new_tokens" | "cancelled"
    layer_stats: dict[int, dict[str, Any]] = field(default_factory=dict)
    chunks: list[ChunkInfo] | None = None  # set when a sink was used


def _pieces(tokenizer: Any, ids: list[int]) -> list[str]:
    if tokenizer is None:
        return [str(i) for i in ids]
    return [str(p) for p in tokenizer.convert_ids_to_tokens(ids)]


def _role(
    i: int, token_id: int, n_prompt: int, prompt_roles: list[str] | None, special: set[int]
) -> str:
    if token_id in special:
        return "special"
    if i >= n_prompt:
        return "generated"
    return prompt_roles[i] if prompt_roles is not None else "content"


def run_capture(
    model: nn.Module,
    input_ids: list[int],
    points: list[CapturePoint],
    *,
    max_new_tokens: int,
    tokenizer: Any = None,
    eos_token_ids: set[int] | None = None,
    top_k: int = 10,
    storage_dtype: torch.dtype = torch.float16,
    prompt_roles: list[str] | None = None,
    special_ids: set[int] | None = None,
    sink: ChunkSink | None = None,
    on_token: Callable[[int, int, str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> CaptureResult:
    if not input_ids:
        raise ValueError("prompt is empty")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if prompt_roles is not None and len(prompt_roles) != len(input_ids):
        raise ValueError("prompt_roles must have one entry per prompt token")
    special = special_ids or set()
    eos = eos_token_ids or set()
    device = next(model.parameters()).device
    model.eval()

    events: list[ForwardEvent] = []
    generated: list[int] = []
    stop_reason = "max_new_tokens"

    with torch.inference_mode(), ActivationRecorder(points, storage_dtype, sink) as rec:
        cache = None
        query = list(input_ids)
        start = 0
        while True:
            if should_stop is not None and should_stop():
                stop_reason = "cancelled"
                break
            positions = list(range(start, start + len(query)))
            rec.begin_event(positions)
            out = model(
                input_ids=torch.tensor([query], device=device),
                cache=cache,
                use_cache=True,
            )
            cache = out.cache
            logits = out.logits[0, -1].float()
            k = min(top_k, logits.shape[-1])
            top = torch.topk(logits, k)
            next_id = int(top.indices[0])  # greedy: argmax (topk is sorted descending)
            events.append(
                ForwardEvent(
                    event_id=len(events),
                    phase="prefill" if not events else "decode",
                    query_positions=positions,
                    predicted_position=positions[-1] + 1,
                    emitted_token_id=next_id,
                    top_k_ids=[int(i) for i in top.indices],
                    top_k_logits=[float(v) for v in top.values],
                )
            )
            generated.append(next_id)
            if on_token is not None:
                on_token(positions[-1] + 1, next_id, _pieces(tokenizer, [next_id])[0])
            if next_id in eos:
                stop_reason = "eos"
                break
            if len(generated) >= max_new_tokens:
                break
            start = positions[-1] + 1
            query = [next_id]

    if stop_reason == "cancelled":
        # Partial output is discarded by the caller; skip the full-run consistency checks.
        return CaptureResult(
            tokens=[],
            events=events,
            points=points,
            activations={},
            positions=[],
            stop_reason=stop_reason,
        )

    all_ids = list(input_ids) + generated
    n_prompt = len(input_ids)
    pieces = _pieces(tokenizer, all_ids)
    tokens = [
        TokenRecord(
            position=i,
            token_id=t,
            piece=pieces[i],
            phase="prompt" if i < n_prompt else "generated",
            recorded=i < len(all_ids) - 1,
            role=_role(i, t, n_prompt, prompt_roles, special),
        )
        for i, t in enumerate(all_ids)
    ]

    activations: dict[int, torch.Tensor] = {}
    recorded_positions: list[int] = []
    stats: dict[int, dict[str, Any]] = {}
    for p in points:
        buf = rec.buffers[p.layer]
        if sink is None:
            pos, vals = rec.layer_values(p.layer)
            activations[p.layer] = vals
        else:
            pos = buf.positions
        if pos != list(range(len(all_ids) - 1)):
            raise RuntimeError(f"layer {p.layer}: recorded positions are not contiguous")
        recorded_positions = list(pos)
        stats[p.layer] = {
            "max_abs": buf.max_abs,
            "nonfinite": buf.nonfinite,
            "fp16_overflow": rec.fp16_overflow(p.layer),
        }

    return CaptureResult(
        tokens=tokens,
        events=events,
        points=points,
        activations=activations,
        positions=recorded_positions,
        stop_reason=stop_reason,
        layer_stats=stats,
        chunks=sink.close() if sink is not None else None,
    )
