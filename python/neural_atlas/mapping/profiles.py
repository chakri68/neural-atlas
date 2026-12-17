"""Prefill-only response profiles: one float per (neuron, probe prompt).

Each prompt is rendered with the chat template and run through one forward pass with the same
``ActivationRecorder`` hooks a normal capture uses. Values are recorded in float32 (the
"detailed" capture profile), so they equal a float32 capture's prompt positions exactly; a
default float16 ``.natlas`` capture rounds the same numbers to half precision.

The profile value of a neuron on a prompt is the mean of its top 3 ``|v|`` over the prompt's
content tokens (all of them when there are fewer than 3). Neurons are in point order: layer,
then index. Everything is written into ``run_dir`` so an interrupted run resumes.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .probes import Probe

TOP_N = 20
TOP_K_VALUE = 3
_VERSION = 1


@dataclass
class TopPairs:
    """Top ``TOP_N`` (probe, token) pairs per neuron by ``|value|``, strongest first.

    Arrays are ``[n_neurons, TOP_N]``; unused slots have ``probe == -1``. ``value`` is signed.
    """

    probe: np.ndarray
    token: np.ndarray
    value: np.ndarray

    def for_neuron(self, n: int) -> list[tuple[int, int, float]]:
        return [
            (int(p), int(t), float(v))
            for p, t, v in zip(self.probe[n], self.token[n], self.value[n], strict=True)
            if p >= 0
        ]


@dataclass
class Profiles:
    values: np.ndarray  # memmap float32 [n_neurons, n_probes]
    widths: list[int]
    done: np.ndarray  # bool [n_probes]
    top_pairs: TopPairs
    token_strings: list[list[str]]  # [probe][token position]; empty until the probe is done

    @property
    def complete(self) -> bool:
        return bool(self.done.all())


def _digest(probes: Sequence[Probe], widths: list[int], model_key: str) -> dict:
    return {
        "version": _VERSION,
        "model_key": model_key,
        "widths": widths,
        "probes": [[p.id, p.prompt] for p in probes],
    }


def _write_atomic(path: Path, write: Callable) -> None:
    """Write via a temp file in the same folder and rename into place."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _save_done(run: Path, done: np.ndarray) -> None:
    _write_atomic(run / "done.npy", lambda f: np.save(f, done))


def _load_done(run: Path, n_probes: int) -> np.ndarray | None:
    try:
        done = np.load(run / "done.npy", allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    if done.dtype != np.bool_ or done.shape != (n_probes,):
        return None
    return done.copy()


def _load_tokens(path: Path, n_probes: int) -> list[list[str]]:
    """Read tokens.jsonl, dropping unparsable lines (a torn tail); rewrite it clean."""
    out: list[list[str]] = [[] for _ in range(n_probes)]
    good: list[str] = []
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            try:
                j, pieces = json.loads(line)
                if not (isinstance(j, int) and 0 <= j < n_probes and isinstance(pieces, list)):
                    raise ValueError
            except (ValueError, TypeError):
                continue
            out[j] = pieces
            good.append(line)
    _write_atomic(path, lambda f: f.write(("\n".join(good) + "\n" if good else "").encode()))
    return out


def _move_aside(run: Path) -> None:
    n = 1
    while (stale := run.with_name(f"{run.name}.stale-{n}")).exists():
        n += 1
    shutil.move(str(run), str(stale))


def _open(path: Path, dtype, shape, fresh: bool) -> np.ndarray:
    mode = "w+" if fresh or not path.exists() else "r+"
    return np.lib.format.open_memmap(path, mode=mode, dtype=dtype, shape=shape)


def _probe_profile(model, tok, points, prompt: str):
    """Return (profile [n_neurons], top_vals, top_tok, pieces) for one prompt (prefill only)."""
    import torch

    from ..capture.recorder import ActivationRecorder
    from ..capture.roles import prompt_token_roles

    templated = bool(getattr(tok, "chat_template", None))
    ids, roles = prompt_token_roles(tok, prompt, chat_template=templated)
    content = [i for i, r in enumerate(roles) if r == "content"]
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode(), ActivationRecorder(points, torch.float32) as rec:
        rec.begin_event(list(range(len(ids))))
        model(input_ids=torch.tensor([ids], device=device), use_cache=True)
    pieces = [str(s) for s in tok.convert_ids_to_tokens(ids)]
    idx = torch.tensor(content, dtype=torch.long)
    prof, tv, tt = [], [], []
    for p in points:
        _, vals = rec.layer_values(p.layer)  # [n_tokens, width] float32
        if not content:  # nothing but special tokens (e.g. all unknown): a silent probe
            prof.append(torch.zeros(p.width))
            tv.append(torch.zeros(p.width, 0))
            tt.append(torch.zeros(p.width, 0, dtype=torch.long))
            continue
        v = vals[idx]  # content tokens only
        a = v.abs()
        prof.append(a.topk(min(TOP_K_VALUE, a.shape[0]), dim=0).values.mean(dim=0))
        top = a.topk(min(TOP_N, a.shape[0]), dim=0).indices  # [k, width]
        tv.append(torch.gather(v, 0, top).T)  # signed, [width, k], sorted by |v|
        tt.append(idx[top].T)  # absolute token positions
    return (
        torch.cat(prof).numpy(),
        torch.cat(tv).numpy(),
        torch.cat(tt).numpy().astype(np.int32),
        pieces,
    )


def _merge(tp: TopPairs, j: int, tv: np.ndarray, tt: np.ndarray) -> None:
    """Fold probe ``j``'s per-neuron top tokens into the running top-N (idempotent per probe)."""
    n, k = tv.shape
    keep = tp.probe != j  # a re-run after a crash replaces its own earlier entries
    old_v = np.where(keep, tp.value, 0.0)
    old_p = np.where(keep, tp.probe, -1)
    old_t = np.where(keep, tp.token, -1)
    cv = np.concatenate([old_v, tv], axis=1)
    cp = np.concatenate([old_p, np.full((n, k), j, np.int32)], axis=1)
    ct = np.concatenate([old_t, tt], axis=1)
    mag = np.where(cp >= 0, np.abs(cv), -1.0)
    order = np.argsort(-mag, axis=1, kind="stable")[:, :TOP_N]
    tp.value[:] = np.take_along_axis(cv, order, 1)
    tp.probe[:] = np.take_along_axis(cp, order, 1)
    tp.token[:] = np.take_along_axis(ct, order, 1)
    unused = tp.probe < 0
    tp.value[unused] = 0.0
    tp.token[unused] = -1


def collect_profiles(
    model,
    tokenizer,
    probes: Sequence[Probe],
    run_dir: str | Path,
    *,
    model_key: str,
    on_progress: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Profiles:
    """Profile every probe, resuming from ``run_dir``. ``should_stop`` is polled between probes;
    when it fires the partial state is kept (``Profiles.complete`` is False).
    ``on_progress(done, total)`` is called once at start and after each probe.

    ``model_key`` identifies model id, revision and dtype. Existing state in ``run_dir`` is
    reused only if its key, probes and widths all match; otherwise it is moved to
    ``<run_dir>.stale-<n>`` and the run starts fresh. Durability: ``done.npy`` and ``meta.json``
    are replaced atomically, a torn ``tokens.jsonl`` tail is dropped (that probe is redone), and
    a probe is flagged done only after its memmaps are flushed. Re-merging a probe's top pairs
    is idempotent, so redoing a probe after any torn write converges to the uninterrupted result.
    An unreadable ``done.npy`` resets the whole run in place (everything is recomputed).
    """
    from ..adapters.gated_mlp import GatedMLPAdapter

    run = Path(run_dir)
    points = GatedMLPAdapter().capture_points(model)
    widths = [p.width for p in points]
    n_neurons, n_probes = sum(widths), len(probes)
    meta = _digest(probes, widths, model_key)
    meta_path = run / "meta.json"
    if run.exists() and any(run.iterdir()):
        try:
            same = json.loads(meta_path.read_text()) == meta
        except (OSError, ValueError):
            same = False
        if not same:
            _move_aside(run)
    run.mkdir(parents=True, exist_ok=True)
    done = _load_done(run, n_probes) if meta_path.exists() else None
    fresh = done is None
    if fresh:
        done = np.zeros(n_probes, dtype=bool)

    values = _open(run / "values.npy", np.float32, (n_neurons, n_probes), fresh)
    top = TopPairs(
        _open(run / "top_probe.npy", np.int32, (n_neurons, TOP_N), fresh),
        _open(run / "top_token.npy", np.int32, (n_neurons, TOP_N), fresh),
        _open(run / "top_value.npy", np.float32, (n_neurons, TOP_N), fresh),
    )
    tokens_path = run / "tokens.jsonl"
    if fresh:
        top.probe[:] = -1
        top.token[:] = -1
        top.value[:] = 0.0
        tokens_path.write_text("")
        _save_done(run, done)
        _write_atomic(meta_path, lambda f: f.write(json.dumps(meta).encode()))
    token_strings = _load_tokens(tokens_path, n_probes)
    for j in range(n_probes):  # a done flag without its tokens means a torn run: redo it
        if done[j] and not token_strings[j]:
            done[j] = False

    if on_progress is not None:
        on_progress(int(done.sum()), n_probes)
    with tokens_path.open("a") as tokens_file:
        for j, probe in enumerate(probes):
            if done[j]:
                continue
            if should_stop is not None and should_stop():
                break
            prof, tv, tt, pieces = _probe_profile(model, tokenizer, points, probe.prompt)
            values[:, j] = prof
            _merge(top, j, tv, tt)
            tokens_file.write(json.dumps([j, pieces]) + "\n")
            tokens_file.flush()
            token_strings[j] = pieces
            for arr in (values, top.probe, top.token, top.value):
                arr.flush()
            done[j] = True
            _save_done(run, done)
            if on_progress is not None:
                on_progress(int(done.sum()), n_probes)
    return Profiles(values, widths, done, top, token_strings)
