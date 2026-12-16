"""Helpers that derive corrupt `.natlas` copies from a valid one (tests and fixtures)."""

from __future__ import annotations

import hashlib
import json
import warnings
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from neural_atlas.natlas.writer import FIXED_DATE


def _info(name: str, compress: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=FIXED_DATE)
    info.compress_type = compress
    info.external_attr = 0o644 << 16
    return info


def rewrite_archive(
    src: Path,
    dst: Path,
    *,
    replace: dict[str, bytes] | None = None,
    drop: Iterable[str] = (),
    add: Iterable[tuple[str, bytes]] = (),
    compress: Iterable[str] = (),
    recompute_checksums: bool = True,
) -> Path:
    """Copy ``src`` to ``dst`` changing entries.

    ``replace`` swaps entry bytes, ``drop`` removes entries, ``add`` appends ``(name, bytes)``
    before checksums.json (a name may repeat an existing one, giving a duplicate entry),
    ``compress`` names entries to store with DEFLATE. With ``recompute_checksums`` the
    checksums.json is rebuilt from the final entries (and not listed for ``add``-ed duplicates
    beyond the last copy); otherwise it is copied through.
    """
    replace = replace or {}
    drop = set(drop)
    compress = set(compress)
    with zipfile.ZipFile(src) as z:
        entries = [(i.filename, replace.get(i.filename, z.read(i))) for i in z.infolist()]
    checks = [(n, d) for n, d in entries if n == "checksums.json"]
    body = [(n, d) for n, d in entries if n != "checksums.json" and n not in drop]
    body += list(add)
    if recompute_checksums:
        sums = {n: hashlib.sha256(d).hexdigest() for n, d in body}
        raw = json.dumps({"algorithm": "sha256", "entries": sums}, separators=(",", ":")).encode()
        checks = [("checksums.json", replace.get("checksums.json", raw))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # duplicate names are the point
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as out:
            for name, data in [*body, *checks]:
                kind = zipfile.ZIP_DEFLATED if name in compress else zipfile.ZIP_STORED
                out.writestr(_info(name, kind), data)
    return Path(dst)


def edit_json(data: bytes, fn: Callable[[Any], Any]) -> bytes:
    """Parse JSON bytes, apply ``fn`` (mutating or returning a value) and re-serialise."""
    obj = json.loads(data)
    result = fn(obj)
    return json.dumps(obj if result is None else result, separators=(",", ":")).encode()


def edit_safetensors_header(data: bytes, fn: Callable[[dict[str, Any]], None]) -> bytes:
    """Rewrite a safetensors header (space-padded to 8 bytes), leaving the data bytes alone."""
    size = int.from_bytes(data[:8], "little")
    header = json.loads(data[8 : 8 + size])
    fn(header)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw + data[8 + size :]


_TINY_WORDS = [
    "what",
    "is",
    "the",
    "capital",
    "of",
    "india",
    "france",
    "a",
    "an",
    "and",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "hello",
    "world",
    "who",
    "where",
    "when",
    "why",
    "how",
    "name",
    "tell",
    "me",
    "about",
    "cat",
    "dog",
    "sun",
    "moon",
    "red",
    "blue",
    "green",
    "yes",
    "no",
    "ok",
    "please",
    "thanks",
    "answer",
    "question",
    "model",
    "user",
]
_CHAT_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}"
    "{% if m['role'] == 'user' %}<start_user> {{ m['content'] }} <end_user> "
    "{% else %}<start_model> {{ m['content'] }} <end_model> {% endif %}"
    "{% endfor %}{% if add_generation_prompt %}<start_model> {% endif %}"
)


def _tiny_tokenizer(vocab_size: int):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    words = ["<pad>", "<bos>", "<eos>", "<unk>", "<start_user>", "<end_user>"]
    words += ["<start_model>", "<end_model>", *_TINY_WORDS]
    words = list(dict.fromkeys(words))
    words += [f"w{i}" for i in range(vocab_size - len(words))]
    assert len(words) == vocab_size, "tiny vocabulary is larger than vocab_size"
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 1)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<pad>",
        chat_template=_CHAT_TEMPLATE,
    )


def save_tiny_model(directory: Path, kind: str = "gemma") -> Path:
    """Write a tiny random model plus tokenizer to ``directory``, fully offline.

    ``kind`` is ``gemma`` or ``llama``. The head is scaled up so greedy choices are separated.
    """
    import torch
    from transformers import (
        Gemma3ForCausalLM,
        Gemma3TextConfig,
        LlamaConfig,
        LlamaForCausalLM,
    )

    common = {"vocab_size": 97, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0}
    if kind == "gemma":
        cfg = Gemma3TextConfig(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            max_position_embeddings=256,
            sliding_window=8,
            tie_word_embeddings=False,
            **common,
        )
        model_cls = Gemma3ForCausalLM
    elif kind == "llama":
        cfg = LlamaConfig(
            hidden_size=32,
            intermediate_size=40,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=256,
            tie_word_embeddings=False,
            **common,
        )
        model_cls = LlamaForCausalLM
    else:
        raise ValueError(f"unknown tiny model kind {kind!r}")
    with torch.random.fork_rng():  # leave the caller's global RNG untouched
        torch.manual_seed(0)
        model = model_cls(cfg).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(20.0)
    directory = Path(directory)
    model.save_pretrained(directory, safe_serialization=True)
    _tiny_tokenizer(97).save_pretrained(directory)
    return directory
