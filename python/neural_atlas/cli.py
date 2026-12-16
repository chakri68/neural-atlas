"""neural-atlas command line."""

from __future__ import annotations

import argparse
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

DTYPES = {"bfloat16": "bfloat16", "float32": "float32"}
STORAGE = {"float16": "float16", "float32": "float32"}


def _capture(args: argparse.Namespace) -> int:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .adapters.gated_mlp import GatedMLPAdapter
    from .capture.generate import run_capture
    from .capture.raw_writer import write_raw_capture

    compute = getattr(torch, DTYPES[args.dtype])
    storage = getattr(torch, STORAGE[args.storage])
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=compute,
        attn_implementation="eager",
        use_safetensors=True,
        trust_remote_code=False,
    ).eval()
    load_s = time.perf_counter() - t0

    adapter = GatedMLPAdapter()
    points = adapter.capture_points(model)

    if args.raw or not getattr(tok, "chat_template", None):
        ids = tok(args.prompt, add_special_tokens=True)["input_ids"]
        templated = False
    else:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": args.prompt}], add_generation_prompt=True, tokenize=True
        )
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        templated = True
    ids = [int(i) for i in ids]
    if len(ids) > args.max_prompt_tokens:
        print(f"prompt is {len(ids)} tokens; limit is {args.max_prompt_tokens}", file=sys.stderr)
        return 2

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
        max_new_tokens=args.max_new_tokens,
        tokenizer=tok,
        eos_token_ids=eos_ids,
        storage_dtype=storage,
    )
    capture_s = time.perf_counter() - t1

    n_prompt = len(ids)
    answer = tok.decode([t.token_id for t in result.tokens[n_prompt:]], skip_special_tokens=True)
    metadata = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "provenance": "recorded",
        "model": {
            "checkpoint": args.model,
            "revision": args.revision,
            **{k: v for k, v in adapter.describe_topology(model).items() if k != "layers"},
        },
        "runtime": {
            "name": "pytorch",
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "python": platform.python_version(),
            "device": "cpu",
            "compute_dtype": args.dtype,
            "attention_backend": "eager",
        },
        "generation": {
            "decoding": "greedy",
            "max_new_tokens": args.max_new_tokens,
            "chat_template": templated,
            "prompt_text": args.prompt,
            "answer_text": answer,
        },
        "timing_s": {"load": round(load_s, 2), "capture": round(capture_s, 2)},
    }
    out = write_raw_capture(result, Path(args.out), metadata)
    overflow = [s for s, v in result.layer_stats.items() if v["fp16_overflow"]]
    print(f"answer: {answer!r}")
    print(
        f"{len(result.tokens)} tokens ({n_prompt} prompt), stop: {result.stop_reason}, "
        f"capture {capture_s:.1f}s -> {out}"
    )
    if overflow:
        print(f"WARNING: float16 overflow in layers {overflow}; rerun with --storage float32")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neural-atlas")
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="run a model locally and record MLP activations")
    cap.add_argument("--model", required=True, help="local model folder or Hugging Face id")
    cap.add_argument("--revision", default=None)
    cap.add_argument("--prompt", required=True)
    cap.add_argument("--raw", action="store_true", help="skip the chat template")
    cap.add_argument("--max-new-tokens", type=int, default=64)
    cap.add_argument("--max-prompt-tokens", type=int, default=256)
    cap.add_argument("--dtype", choices=DTYPES, default="bfloat16")
    cap.add_argument("--storage", choices=STORAGE, default="float16")
    cap.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "capture":
        return _capture(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
