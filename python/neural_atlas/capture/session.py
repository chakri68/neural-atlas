"""Reusable capture-session API: size estimate, token callbacks, cancellation, profiles."""

from __future__ import annotations

import platform
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .model_io import CaptureSummary, resolve_revision

# The profile is implied by capture.storage_dtype; the manifest has no profile field.
PROFILE_STORAGE = {"standard": "float16", "detailed": "float32"}
_BYTES = {"float16": 2, "float32": 4}


@dataclass
class CaptureRequest:
    prompt: str
    max_new_tokens: int = 64
    max_prompt_tokens: int = 256
    profile: Literal["standard", "detailed"] = "standard"
    raw: bool = False


@dataclass
class Estimate:
    """Upper-bound chunk tensor bytes. Excludes zoom-out tiles (built on demand)."""

    prompt_tokens: int
    max_positions: int
    total_bytes: int
    max_layer_bytes: int
    per_layer_bytes: list[int]  # one entry per layer, in layer order


@dataclass
class Cancelled:
    generated: int = 0


class PromptTooLong(Exception):
    def __init__(self, n: int, limit: int):
        super().__init__(f"prompt is {n} tokens; limit is {limit}")
        self.n = n
        self.limit = limit


def _text_config(config: Any) -> Any:
    return getattr(config, "text_config", None) or config


def _layer_widths(value: Any, n_layers: int) -> list[int]:
    def ok(w: Any) -> bool:
        return isinstance(w, int) and not isinstance(w, bool) and w > 0

    if ok(value):
        return [value] * n_layers
    if isinstance(value, (list, tuple)) and len(value) == n_layers and all(ok(w) for w in value):
        return list(value)
    raise ValueError(
        f"intermediate_size must be a positive int or a list of {n_layers} positive ints, "
        f"got {value!r}"
    )


def _prompt_ids(tokenizer: Any, req: CaptureRequest) -> tuple[list[int], list[str], bool]:
    from .roles import prompt_token_roles

    templated = not req.raw and bool(getattr(tokenizer, "chat_template", None))
    ids, roles = prompt_token_roles(tokenizer, req.prompt, chat_template=templated)
    return ids, roles, templated


def config_layer_widths(model_config: Any) -> list[int]:
    """MLP width of every layer, from the config alone. Raises ``ValueError`` if it is odd."""
    cfg = _text_config(model_config)
    n_layers = getattr(cfg, "num_hidden_layers", None)
    if not isinstance(n_layers, int) or isinstance(n_layers, bool) or n_layers < 1:
        raise ValueError(f"num_hidden_layers must be a positive int, got {n_layers!r}")
    return _layer_widths(getattr(cfg, "intermediate_size", None), n_layers)


def estimate(model_config: Any, tokenizer: Any, req: CaptureRequest) -> Estimate:
    """Upper-bound archive tensor size from the config and tokenizer alone (no weights)."""
    widths = config_layer_widths(model_config)
    ids, _, _ = _prompt_ids(tokenizer, req)
    # The last emitted token is never fed back, so recorded positions = prompt + new - 1.
    max_positions = len(ids) + req.max_new_tokens - 1
    unit = max_positions * _BYTES[PROFILE_STORAGE[req.profile]]
    return Estimate(
        prompt_tokens=len(ids),
        max_positions=max_positions,
        total_bytes=unit * sum(widths),
        max_layer_bytes=unit * max(widths),
        per_layer_bytes=[unit * w for w in widths],
    )


def capture_to_file(
    model,
    tokenizer,
    req: CaptureRequest,
    *,
    out: Path,
    model_id: str,
    revision: str | None,
    revision_resolved: bool = False,
    dtype: str,
    device: str,
    on_event: Callable[[dict], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> CaptureSummary | Cancelled:
    """Capture one prompt into ``out``.

    ``progress.total`` is an upper bound (``max_new_tokens``): generation may stop earlier at EOS.
    Raises ``PromptTooLong`` before any forward pass. Returns ``Cancelled`` (and writes
    nothing) when ``should_stop`` fires. With ``revision_resolved`` the caller has already
    pinned ``revision`` (``None`` for a local folder) and the hub cache is not consulted.
    """
    import torch
    import transformers

    from ..adapters.gated_mlp import GatedMLPAdapter
    from ..natlas.chunks import ChunkSink
    from ..natlas.writer import remove_stale_temps, temp_prefix, write_natlas
    from .generate import run_capture

    def emit(event: dict) -> None:
        if on_event is not None:
            on_event(event)

    tok = tokenizer
    storage = PROFILE_STORAGE[req.profile]
    storage_dtype = getattr(torch, storage)
    adapter = GatedMLPAdapter()
    points = adapter.capture_points(model)

    ids, roles, templated = _prompt_ids(tok, req)
    if len(ids) > req.max_prompt_tokens:
        raise PromptTooLong(len(ids), req.max_prompt_tokens)

    eos = tok.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and gen_cfg.eos_token_id is not None:
        g = gen_cfg.eos_token_id
        eos_ids |= set(g if isinstance(g, list) else [g])

    if not revision_resolved:
        revision = resolve_revision(model_id, revision, model.config)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for stale in remove_stale_temps(out):
        emit(
            {
                "type": "warning",
                "message": f"removed stale temp {stale.name} from an earlier interrupted capture",
            }
        )
    work = Path(tempfile.mkdtemp(prefix=f"{temp_prefix(out)}chunks.", dir=out.parent))
    try:
        sink = ChunkSink(work, {p.layer: p.width for p in points}, storage_dtype)
        pieces = [str(p) for p in tok.convert_ids_to_tokens(ids)]
        emit({"type": "phase", "state": "prefill"})
        for i, (tid, piece) in enumerate(zip(ids, pieces, strict=True)):
            emit(
                {"type": "token", "position": i, "piece": piece, "token_id": tid, "phase": "prompt"}
            )
        done = 0

        def on_token(position: int, token_id: int, piece: str) -> None:
            nonlocal done
            if done == 0:  # the prefill forward has finished
                emit({"type": "phase", "state": "decoding"})
            done += 1
            emit(
                {
                    "type": "token",
                    "position": position,
                    "piece": piece,
                    "token_id": token_id,
                    "phase": "generated",
                }
            )
            emit({"type": "progress", "done": done, "total": req.max_new_tokens})

        t1 = time.perf_counter()
        result = run_capture(
            model,
            ids,
            points,
            max_new_tokens=req.max_new_tokens,
            tokenizer=tok,
            eos_token_ids=eos_ids,
            storage_dtype=storage_dtype,
            prompt_roles=roles,
            special_ids=set(tok.all_special_ids),
            sink=sink,
            on_token=on_token,
            should_stop=should_stop,
        )
        capture_s = time.perf_counter() - t1
        if result.stop_reason == "cancelled":
            return Cancelled(generated=done)

        emit({"type": "phase", "state": "finalizing"})
        n_prompt = len(ids)
        answer = tok.decode(
            [t.token_id for t in result.tokens[n_prompt:]], skip_special_tokens=True
        )
        metadata = {
            "provenance": "recorded",
            "model": {
                "checkpoint": model_id,
                "revision": revision,
                **{k: v for k, v in adapter.describe_topology(model).items() if k != "layers"},
            },
            "runtime": {
                "name": "pytorch",
                "torch_version": torch.__version__,
                "transformers_version": transformers.__version__,
                "python": platform.python_version(),
                "device": device,
                "compute_dtype": dtype,
                "attention_backend": "eager",
            },
            "capture": {"max_new_tokens": req.max_new_tokens, "chat_template": templated},
            "text": {"prompt": req.prompt, "answer": answer},
        }
        written = write_natlas(result, out, metadata)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    overflow = [s for s, v in result.layer_stats.items() if v["fp16_overflow"]]
    return CaptureSummary(
        out=Path(written),
        n_tokens=len(result.tokens),
        n_prompt=n_prompt,
        stop_reason=str(result.stop_reason),
        answer=answer,
        capture_s=capture_s,
        overflow_layers=overflow,
    )
