"""Model loading and checkpoint helpers shared by the CLI and the capture session."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DTYPES = {"bfloat16": "bfloat16", "float32": "float32"}
STORAGE = {"float16": "float16", "float32": "float32"}


@dataclass
class CaptureSummary:
    out: Path
    n_tokens: int
    n_prompt: int
    stop_reason: str
    answer: str
    capture_s: float
    overflow_layers: list[int] = field(default_factory=list)


def load_model(model_id: str, revision: str | None, dtype: str):
    """Load model and tokenizer for capture (eager attention, safetensors only)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=getattr(torch, DTYPES[dtype]),
        attn_implementation="eager",
        use_safetensors=True,
        trust_remote_code=False,
    ).eval()
    return model, tok


def resolve_revision(model_id: str, revision: str | None, config=None) -> str | None:
    """Pin the commit hash of a loaded checkpoint from the Hugging Face cache snapshot path.

    A local directory has no hub revision, so ``revision`` is returned as given. Otherwise the
    cached ``config.json`` lives at ``.../snapshots/<commit>/config.json``; failing that, fall
    back to ``config._commit_hash`` and then ``revision``.
    """
    if Path(model_id).is_dir():
        return revision
    try:
        from transformers.utils import cached_file

        found = cached_file(
            model_id,
            "config.json",
            revision=revision,
            local_files_only=True,
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
    except (OSError, ValueError):
        found = None
    if found:
        snapshot = Path(found).parent
        if snapshot.parent.name == "snapshots":
            return snapshot.name
    return getattr(config, "_commit_hash", None) or revision
