"""neural-atlas command line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .capture.model_io import (
    DTYPES,
    STORAGE,
    CaptureSummary,
    load_model,
    resolve_revision,
)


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
    """Capture one prompt into ``out`` and print a summary; None if the prompt is too long."""
    from .capture.session import PROFILE_STORAGE, CaptureRequest, PromptTooLong, capture_to_file

    profile = next((k for k, v in PROFILE_STORAGE.items() if v == storage), None)
    if profile is None:
        raise ValueError(f"unsupported storage dtype {storage!r}")
    req = CaptureRequest(
        prompt,
        max_new_tokens=max_new_tokens,
        max_prompt_tokens=max_prompt_tokens,
        profile=profile,
        raw=raw,
    )

    def show_warning(event: dict) -> None:
        if event["type"] == "warning":
            print(event["message"])

    try:
        summary = capture_to_file(
            model,
            tokenizer,
            req,
            out=Path(out),
            model_id=model_id,
            revision=revision,
            dtype=dtype,
            device=str(getattr(model, "device", "cpu")),
            on_event=show_warning,
        )
    except PromptTooLong as e:
        print(f"prompt is {e.n} tokens; limit is {e.limit}", file=sys.stderr)
        return None
    assert isinstance(summary, CaptureSummary)  # no should_stop, so never cancelled
    print(f"answer: {summary.answer!r}")
    print(
        f"{summary.n_tokens} tokens ({summary.n_prompt} prompt), stop: {summary.stop_reason}, "
        f"capture {summary.capture_s:.1f}s -> {summary.out}"
    )
    if summary.overflow_layers:
        print(
            f"WARNING: float16 overflow in layers {summary.overflow_layers}; "
            "rerun with --storage float32"
        )
    return summary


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


DEFAULT_PROBES = Path(__file__).resolve().parents[1] / "probes" / "mapping-v1.json"


def _k_list(text: str) -> tuple[int, ...]:
    try:
        ks = tuple(int(t) for t in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid k list: {text!r}") from None
    if not ks or any(not 2 <= k <= 24 for k in ks):
        raise argparse.ArgumentTypeError("every k must be between 2 and 24")
    return ks


def _map(args: argparse.Namespace) -> int:
    try:
        return _map_run(args)
    except (ValueError, OSError) as e:  # includes MapError, bad probe files, unwritable output
        print(f"error: {e}", file=sys.stderr)
        return 2


def _map_run(args: argparse.Namespace) -> int:
    from .mapping.mapfile import model_slug
    from .mapping.probes import load_probes, probe_set_digest
    from .mapping.run import run_map

    if not 0 <= args.seed < 2**32:
        print("error: --seed must be between 0 and 2^32-1", file=sys.stderr)
        return 2
    probes_path = Path(args.probes)
    probes = load_probes(probes_path)
    out = Path(args.out or f"{model_slug(args.model)}.map.json")
    if out.exists() and not args.force:
        print(f"error: {out} exists (use --force to replace it, or --out)", file=sys.stderr)
        return 2
    run_dir = Path(args.run_dir or out.with_name(out.name.removesuffix(".json") + ".run"))
    model, tok = load_model(args.model, args.revision, args.dtype)
    revision = resolve_revision(args.model, args.revision, getattr(model, "config", None))
    print(f"model {args.model} (revision {revision}); profiles in {run_dir}", flush=True)

    def stage(name: str, k: int | None) -> None:
        print(f"clustering k={k}" if name == "clustering" else name, flush=True)

    data = run_map(
        model,
        tok,
        probes,
        model_id=args.model,
        revision=revision,
        dtype=args.dtype,
        probe_set_id=probes_path.name.removesuffix(".json"),
        probe_sha256=probe_set_digest(probes_path),
        run_dir=run_dir,
        out=out,
        k_list=args.k_list,
        seed=args.seed,
        on_progress=lambda done, total: print(f"probes {done}/{total}", flush=True),
        on_stage=stage,
    )
    assert data is not None  # no should_stop was given
    ari = data.settings["ari"]
    print(f"k={data.settings['k']} (stability ARI {ari:.3f}), {len(data.parts)} parts -> {out}")
    return 0


def _print_parts(data) -> None:
    from .mapping.naming import fires_most_on

    count = data.probe_set["count"]
    for p in data.parts:
        shown = p["name"] if p["name"] is not None else f"auto: {p['auto_name']}"
        state = "reviewed" if p["reviewed"] else "unreviewed"
        print(f"part {p['id']}: {shown}  [{state}, {p['size']} neurons]")
        if p["name"] is not None:
            print(f"  auto name: {p['auto_name']}")
        quiet = p["id"] == data.settings["k"]
        fires = ", ".join(fires_most_on(p["tag_lift"], p["top_tokens"], quiet=quiet)) or "-"
        print(f"  Fires most on: {fires}")
        print(f"  From {count} probe prompts")
        lifts = sorted(p["tag_lift"].items(), key=lambda kv: (-kv[1], kv[0]))
        print("  tag lift: " + ", ".join(f"{t} {v:+.2f}" for t, v in lifts))
        print("  top tokens: " + (", ".join(repr(t) for t in p["top_tokens"]) or "-"))
        print("  top prompts:")
        for tp in p["top_prompts"][:3]:
            print(f"    {tp['score']:+.2f} {tp['id']}: {tp['prompt']}")


def _map_names(args: argparse.Namespace) -> int:
    from .mapping.mapfile import read_map, set_names

    names: dict[int, str] = {}
    for item in args.set:
        pid, sep, name = item.partition("=")
        pid = pid.strip()
        if not sep or not pid.isascii() or not pid.isdecimal():
            print(
                f"error: --set {item!r} must look like ID=NAME with a numeric ID", file=sys.stderr
            )
            return 2
        names[int(pid)] = name
    try:
        if names or args.approve_all:
            data = set_names(args.file, names, args.approve_all)
        else:
            data = read_map(args.file)
    except ValueError as e:  # MapError is a ValueError
        print(f"error: {e}", file=sys.stderr)
        return 2
    _print_parts(data)
    return 0


LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")
HOST_MESSAGE = (
    "neural-atlas serve only binds to this computer (127.0.0.1); remote access is not supported."
)
BUILD_MESSAGE = "Build the web app first: pnpm --filter web build"
DEFAULT_UI = Path(__file__).resolve().parents[2] / "apps" / "web" / "dist"


def _serve(args: argparse.Namespace) -> int:
    if args.host not in LOOPBACK_HOSTS:
        print(HOST_MESSAGE, file=sys.stderr)
        return 2
    ui = Path(args.ui)
    if not (ui / "index.html").is_file():
        print(BUILD_MESSAGE, file=sys.stderr)
        return 2
    import secrets

    import uvicorn
    from huggingface_hub.constants import HF_HUB_CACHE

    from .server.app import create_app
    from .server.jobs import JobManager
    from .server.models import ModelRegistry

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = ModelRegistry([Path(p) for p in args.models_root], hf_cache=Path(HF_HUB_CACHE))
    jobs = JobManager(registry, out_dir, dtype=args.dtype)
    token = secrets.token_urlsafe(32)  # never printed, logged or written to disk
    app = create_app(registry, jobs, ui, token, args.port)
    shown = "[::1]" if args.host == "::1" else "127.0.0.1"
    print(f"Neural Atlas lab: http://{shown}:{args.port}/")
    print(f"Recordings are saved in {out_dir}", flush=True)
    try:
        # The app's lifespan shuts the job manager down; open event streams get 3 s to close.
        uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=3)
    finally:
        jobs.shutdown()  # idempotent; covers a failed bind, where the lifespan never ran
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
    mp = sub.add_parser("map", help="find a model's neuron parts by clustering probe profiles")
    mp.add_argument("--model", required=True, help="local model folder or Hugging Face id")
    mp.add_argument("--revision", default=None)
    mp.add_argument("--probes", default=str(DEFAULT_PROBES), help="probe set JSON file")
    mp.add_argument("--out", default=None, help="map file (default <model-slug>.map.json)")
    mp.add_argument("--force", action="store_true", help="replace an existing map file")
    mp.add_argument("--k-list", type=_k_list, default=(12, 16, 20, 24), metavar="K,K,...")
    mp.add_argument("--run-dir", default=None, help="resumable profile folder")
    mp.add_argument("--seed", type=int, default=0, help="random seed, 0..2^32-1")
    mp.add_argument("--dtype", choices=DTYPES, default="float32")
    names = sub.add_parser("map-names", help="list a map's parts for review, or set their names")
    names.add_argument("file")
    names.add_argument(
        "--set", action="append", default=[], metavar="ID=NAME", help="name a part (repeatable)"
    )
    names.add_argument("--approve-all", action="store_true", help="mark every part reviewed")
    srv = sub.add_parser("serve", help="start the local model lab on this computer")
    srv.add_argument("--host", default="127.0.0.1", help="127.0.0.1, ::1 or localhost only")
    srv.add_argument("--port", type=_bounded_int(1, 65535), default=8765)
    srv.add_argument(
        "--models-root",
        action="append",
        default=[],
        metavar="DIR",
        help="folder holding model folders (repeatable)",
    )
    srv.add_argument("--out-dir", default="neural-atlas-recordings", metavar="DIR")
    srv.add_argument("--ui", default=str(DEFAULT_UI), metavar="DIR", help="built web app")
    srv.add_argument("--dtype", choices=DTYPES, default="float32")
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
    if args.command == "serve":
        return _serve(args)
    if args.command == "map":
        return _map(args)
    if args.command == "map-names":
        return _map_names(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
