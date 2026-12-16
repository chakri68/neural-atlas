"""neural-atlas command line."""

from __future__ import annotations

import argparse
import platform
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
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


def load_model(model_id: str, revision: str | None, dtype: str):
    """Load model and tokenizer for capture (eager attention, safetensors only)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=getattr(torch, DTYPES[dtype]),
        attn_implementation="eager",
        use_safetensors=True,
        trust_remote_code=False,
    ).eval()
    return model, tok


def capture_prompt(
    model,
    tokenizer,
    prompt: str,
    *,
    out: Path,
    max_new_tokens: int,
    max_prompt_tokens: int,
    storage: str,
    raw: bool,
    model_id: str,
    revision: str | None,
    dtype: str,
    load_s: float | None = None,
) -> CaptureSummary | None:
    """Capture one prompt into ``out``; returns None if the prompt is too long."""
    import torch
    import transformers

    from .adapters.gated_mlp import GatedMLPAdapter
    from .capture.generate import run_capture
    from .capture.raw_writer import write_raw_capture

    tok = tokenizer
    adapter = GatedMLPAdapter()
    points = adapter.capture_points(model)

    if raw or not getattr(tok, "chat_template", None):
        ids = tok(prompt, add_special_tokens=True)["input_ids"]
        templated = False
    else:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True
        )
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        templated = True
    ids = [int(i) for i in ids]
    if len(ids) > max_prompt_tokens:
        print(f"prompt is {len(ids)} tokens; limit is {max_prompt_tokens}", file=sys.stderr)
        return None

    eos = tok.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and gen_cfg.eos_token_id is not None:
        g = gen_cfg.eos_token_id
        eos_ids |= set(g if isinstance(g, list) else [g])

    t1 = time.perf_counter()
    result = run_capture(
        model,
        ids,
        points,
        max_new_tokens=max_new_tokens,
        tokenizer=tok,
        eos_token_ids=eos_ids,
        storage_dtype=getattr(torch, STORAGE[storage]),
    )
    capture_s = time.perf_counter() - t1

    n_prompt = len(ids)
    answer = tok.decode([t.token_id for t in result.tokens[n_prompt:]], skip_special_tokens=True)
    timing = {"capture": round(capture_s, 2)}
    if load_s is not None:
        timing = {"load": round(load_s, 2), **timing}
    metadata = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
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
            "device": "cpu",
            "compute_dtype": dtype,
            "attention_backend": "eager",
        },
        "generation": {
            "decoding": "greedy",
            "max_new_tokens": max_new_tokens,
            "chat_template": templated,
            "prompt_text": prompt,
            "answer_text": answer,
        },
        "timing_s": timing,
    }
    written = write_raw_capture(result, Path(out), metadata)
    overflow = [s for s, v in result.layer_stats.items() if v["fp16_overflow"]]
    print(f"answer: {answer!r}")
    print(
        f"{len(result.tokens)} tokens ({n_prompt} prompt), stop: {result.stop_reason}, "
        f"capture {capture_s:.1f}s -> {written}"
    )
    if overflow:
        print(f"WARNING: float16 overflow in layers {overflow}; rerun with --storage float32")
    return CaptureSummary(
        out=Path(written),
        n_tokens=len(result.tokens),
        n_prompt=n_prompt,
        stop_reason=str(result.stop_reason),
        answer=answer,
        capture_s=capture_s,
    )


def _bounded_int(lo: int, hi: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid integer: {text!r}") from None
        if not lo <= value <= hi:
            raise argparse.ArgumentTypeError(f"must be between {lo} and {hi} (spec section 9)")
        return value

    return parse


def _capture(args: argparse.Namespace) -> int:
    if Path(args.out).exists():
        print(f"error: --out {args.out} already exists", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    model, tok = load_model(args.model, args.revision, args.dtype)
    load_s = time.perf_counter() - t0
    summary = capture_prompt(
        model,
        tok,
        args.prompt,
        out=Path(args.out),
        max_new_tokens=args.max_new_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        storage=args.storage,
        raw=args.raw,
        model_id=args.model,
        revision=args.revision,
        dtype=args.dtype,
        load_s=load_s,
    )
    return 2 if summary is None else 0


def _capture_suite(args: argparse.Namespace) -> int:
    from .capture.suite import load_suite, run_suite

    prompts = load_suite(Path(args.suite))
    model, tok = load_model(args.model, args.revision, args.dtype)
    statuses = run_suite(
        model,
        tok,
        prompts,
        Path(args.out_dir),
        max_new_tokens=args.max_new_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        storage=args.storage,
        raw=False,
        model_id=args.model,
        revision=args.revision,
        dtype=args.dtype,
    )
    for pid, status in statuses.items():
        print(f"{pid}: {status}")
    return 0 if any(s in ("captured", "skipped-existing") for s in statuses.values()) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neural-atlas")
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="run a model locally and record MLP activations")
    cap.add_argument("--model", required=True, help="local model folder or Hugging Face id")
    cap.add_argument("--revision", default=None)
    cap.add_argument("--prompt", required=True)
    cap.add_argument("--raw", action="store_true", help="skip the chat template")
    cap.add_argument("--max-new-tokens", type=_bounded_int(1, 128), default=64)
    cap.add_argument("--max-prompt-tokens", type=_bounded_int(1, 256), default=256)
    cap.add_argument("--dtype", choices=DTYPES, default="float32")
    cap.add_argument("--storage", choices=STORAGE, default="float16")
    cap.add_argument("--out", required=True)
    suite = sub.add_parser("capture-suite", help="capture a prompt suite with one model load")
    suite.add_argument("--model", required=True, help="local model folder or Hugging Face id")
    suite.add_argument("--revision", default=None)
    suite.add_argument("--suite", required=True, help="suite JSON file")
    suite.add_argument("--out-dir", required=True)
    suite.add_argument("--max-new-tokens", type=_bounded_int(1, 128), default=64)
    suite.add_argument("--max-prompt-tokens", type=_bounded_int(1, 256), default=256)
    suite.add_argument("--dtype", choices=DTYPES, default="float32")
    suite.add_argument("--storage", choices=STORAGE, default="float16")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "capture":
        return _capture(args)
    if args.command == "capture-suite":
        return _capture_suite(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
