"""neural-atlas command line."""

from __future__ import annotations

import argparse
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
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


def _g(v: float | None) -> str:
    return "None" if v is None else f"{v:.4g}"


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
) -> CaptureSummary | None:
    """Capture one prompt into ``out``; returns None if the prompt is too long."""
    import torch
    import transformers

    from .adapters.gated_mlp import GatedMLPAdapter
    from .capture.generate import run_capture
    from .capture.roles import prompt_token_roles
    from .natlas.chunks import ChunkSink
    from .natlas.writer import remove_stale_temps, temp_prefix, write_natlas

    tok = tokenizer
    adapter = GatedMLPAdapter()
    points = adapter.capture_points(model)

    templated = not raw and bool(getattr(tok, "chat_template", None))
    ids, roles = prompt_token_roles(tok, prompt, chat_template=templated)
    if len(ids) > max_prompt_tokens:
        print(f"prompt is {len(ids)} tokens; limit is {max_prompt_tokens}", file=sys.stderr)
        return None

    eos = tok.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and gen_cfg.eos_token_id is not None:
        g = gen_cfg.eos_token_id
        eos_ids |= set(g if isinstance(g, list) else [g])

    revision = resolve_revision(model_id, revision, model.config)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for stale in remove_stale_temps(out):
        print(f"removed stale temp {stale.name} from an earlier interrupted capture")
    work = Path(tempfile.mkdtemp(prefix=f"{temp_prefix(out)}chunks.", dir=out.parent))
    try:
        sink = ChunkSink(work, {p.layer: p.width for p in points}, getattr(torch, STORAGE[storage]))
        t1 = time.perf_counter()
        result = run_capture(
            model,
            ids,
            points,
            max_new_tokens=max_new_tokens,
            tokenizer=tok,
            eos_token_ids=eos_ids,
            storage_dtype=getattr(torch, STORAGE[storage]),
            prompt_roles=roles,
            special_ids=set(tok.all_special_ids),
            sink=sink,
        )
        capture_s = time.perf_counter() - t1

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
                "device": "cpu",
                "compute_dtype": dtype,
                "attention_backend": "eager",
            },
            "capture": {"max_new_tokens": max_new_tokens, "chat_template": templated},
            "text": {"prompt": prompt, "answer": answer},
        }
        written = write_natlas(result, out, metadata)
    finally:
        shutil.rmtree(work, ignore_errors=True)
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
    if not str(args.out).endswith(".natlas"):
        print(f"error: --out {args.out} must end in .natlas", file=sys.stderr)
        return 2
    if Path(args.out).exists():
        print(f"error: --out {args.out} already exists", file=sys.stderr)
        return 2
    model, tok = load_model(args.model, args.revision, args.dtype)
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


def _validate(args: argparse.Namespace) -> int:
    from .natlas.validate import validate_natlas

    problems = validate_natlas(Path(args.path))
    for problem in problems:
        print(problem)
    return 1 if problems else 0


def _inspect(args: argparse.Namespace) -> int:
    from collections import Counter

    from .natlas.reader import open_natlas
    from .natlas.validate import validate_natlas

    path = Path(args.path)
    problems = validate_natlas(path)
    if problems:
        print(f"{path} is not a valid natlas archive:")
        for problem in problems:
            print(f"  {problem}")
        return 1
    a = open_natlas(path)
    m = a.manifest
    model = m["model"]
    roles = Counter(t["role"] for t in a.tokens)
    chunks = a.tensor_index["chunks"]
    layers = {c["layer"] for c in chunks}
    widths = sorted({c["shape"][1] for c in chunks})
    print(
        f"checkpoint: {model['checkpoint']} ({model['architecture']}, revision {model['revision']})"
    )
    print(f"trace: {m['trace_id']} {m['status']} {m['provenance']} created {m['created_at']}")
    role_text = ", ".join(f"{r}={n}" for r, n in sorted(roles.items()))
    print(f"tokens: {len(a.tokens)} ({role_text})")
    print(f"prompt: {m['text']['prompt']!r}")
    print(f"answer: {m['text']['answer']!r}")
    print(f"layers x width: {len(layers)} x {'/'.join(map(str, widths))}")
    print(f"chunks: {len(chunks)}")
    print(f"size: {path.stat().st_size} bytes")
    for kind, body in a.stats["kinds"].items():
        first = body["layers"][0] if body["layers"] else None
        if first is None:
            continue
        pct = dict(zip(a.stats["pct_levels"], first["percentiles_all"], strict=False))
        print(
            f"stats {kind} layer {first['layer']}: p50={pct[50]:.4g} p99={pct[99]:.4g} "
            f"p99.9={pct[99.9]:.4g} max={_g(first['max']['value'])}"
        )
    return 0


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
    val = sub.add_parser("validate", help="check a .natlas archive; exit 1 lists problems")
    val.add_argument("path")
    insp = sub.add_parser("inspect", help="summarise a .natlas archive")
    insp.add_argument("path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "capture":
        return _capture(args)
    if args.command == "capture-suite":
        return _capture_suite(args)
    if args.command == "validate":
        return _validate(args)
    if args.command == "inspect":
        return _inspect(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
