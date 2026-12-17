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


def _digest(probes: Sequence[Probe], widths: list[int]) -> dict:
    return {
        "version": _VERSION,
        "widths": widths,
        "probes": [[p.id, p.prompt] for p in probes],
    }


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
    on_progress: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Profiles:
    """Profile every probe, resuming from ``run_dir``. ``should_stop`` is polled between probes;
    when it fires the partial state is kept (``Profiles.complete`` is False).
    ``on_progress(done, total)`` is called once at start and after each probe.
    """
    from ..adapters.gated_mlp import GatedMLPAdapter

    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    points = GatedMLPAdapter().capture_points(model)
    widths = [p.width for p in points]
    n_neurons, n_probes = sum(widths), len(probes)
    meta_path = run / "meta.json"
    meta = _digest(probes, widths)
    fresh = not (meta_path.exists() and json.loads(meta_path.read_text()) == meta)

    values = _open(run / "values.npy", np.float32, (n_neurons, n_probes), fresh)
    top = TopPairs(
        _open(run / "top_probe.npy", np.int32, (n_neurons, TOP_N), fresh),
        _open(run / "top_token.npy", np.int32, (n_neurons, TOP_N), fresh),
        _open(run / "top_value.npy", np.float32, (n_neurons, TOP_N), fresh),
    )
    tokens_path = run / "tokens.jsonl"
    if fresh:
        done = np.zeros(n_probes, dtype=bool)
        top.probe[:] = -1
        top.token[:] = -1
        top.value[:] = 0.0
        tokens_path.write_text("")
        np.save(run / "done.npy", done)
        meta_path.write_text(json.dumps(meta))
    done = np.load(run / "done.npy")
    token_strings: list[list[str]] = [[] for _ in range(n_probes)]
    for line in tokens_path.read_text().splitlines():
        j, pieces = json.loads(line)
        token_strings[j] = pieces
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
            np.save(run / "done.npy", done)
            if on_progress is not None:
                on_progress(int(done.sum()), n_probes)
    return Profiles(values, widths, done, top, token_strings)
