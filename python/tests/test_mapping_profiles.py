import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from neural_atlas.adapters.gated_mlp import GatedMLPAdapter
from neural_atlas.capture.generate import run_capture
from neural_atlas.capture.model_io import load_model
from neural_atlas.capture.roles import prompt_token_roles
from neural_atlas.mapping.probes import Probe, load_probes, probe_set_digest
from neural_atlas.mapping.profiles import collect_profiles
from neural_atlas.natlas.testing import save_tiny_model

KEY = "tiny@none:float32"
REAL = Path(__file__).resolve().parents[1] / "probes" / "mapping-v1.json"
TAGS = {
    "arithmetic", "code", "geography", "french", "spanish", "emotion",
    "dates-time", "lists-formatting", "science", "dialogue", "names-people",
}  # fmt: skip


def write(tmp_path, items):
    p = tmp_path / "p.json"
    p.write_text(json.dumps(items))
    return p


def item(i="a-1", tags=("code",), prompt="hello"):
    return {"id": i, "tags": list(tags), "prompt": prompt}


# ---- loader ----------------------------------------------------------------


def test_loader_accepts_caps(tmp_path):
    probes = load_probes(write(tmp_path, [item("a" * 128, ("t" * 64,), "p" * 2000)]))
    assert len(probes) == 1


def test_loader_accepts_valid(tmp_path):
    probes = load_probes(write(tmp_path, [item("a-1"), item("b-2", ("code", "science"))]))
    assert probes[1] == Probe("b-2", ("code", "science"), "hello")


@pytest.mark.parametrize(
    "bad",
    [
        [item("a"), item("a")],
        [item("Bad_Id")],
        [item("")],
        [item("a", prompt="")],
        [item("a", prompt="   ")],
        [item("a", tags=())],
        [item("a", tags=("",))],
        [item("a" * 129)],
        [item("a", tags=("t" * 65,))],
        [item("a", prompt="p" * 2001)],
        {"not": "a list"},
        [],
    ],
)
def test_loader_rejects(tmp_path, bad):
    with pytest.raises(ValueError):
        load_probes(write(tmp_path, bad))


def test_real_probe_set():
    probes = load_probes(REAL)
    assert len(probes) >= 400
    counts = Counter(t for p in probes for t in p.tags)
    assert set(counts) == TAGS
    assert min(counts.values()) >= 35
    assert all(1 <= len(p.tags) <= 2 for p in probes)
    assert all(len(p.prompt) < 400 for p in probes)
    assert probe_set_digest(REAL) == hashlib.sha256(REAL.read_bytes()).hexdigest()
    assert probe_set_digest(REAL) == probe_set_digest(REAL)


# ---- profiles --------------------------------------------------------------


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    d = save_tiny_model(tmp_path_factory.mktemp("tiny"))
    return load_model(str(d), None, "float32")


PROBES = [
    Probe("p-1", ("code",), "what is the capital of india"),
    Probe("p-2", ("science",), "what is the capital of india what is the capital"),
    Probe("p-3", ("emotion",), "hello"),
    Probe("p-4", ("emotion",), "india"),
    Probe("p-5", ("code",), "the capital of the capital of india is what"),
]


def direct(model, tok, prompt):
    """Per-layer [n_content, width] float32 values from a normal capture of the same prompt."""
    ids, roles = prompt_token_roles(tok, prompt, chat_template=True)
    points = GatedMLPAdapter().capture_points(model)
    res = run_capture(
        model, ids, points, max_new_tokens=1, storage_dtype=torch.float32,
        prompt_roles=roles, special_ids=set(tok.all_special_ids),
    )  # fmt: skip
    content = [i for i, r in enumerate(roles) if r == "content"]
    acts = torch.cat([res.activations[p.layer] for p in points], dim=1)
    return acts[content].numpy(), content, ids, roles


def expected_profile(vals):
    a = np.abs(vals)
    k = min(3, a.shape[0])
    return np.sort(a, axis=0)[::-1][:k].mean(axis=0)


def test_profile_matches_direct_capture(loaded, tmp_path):
    model, tok = loaded
    prof = collect_profiles(model, tok, PROBES, tmp_path / "run", model_key=KEY)
    assert prof.values.shape == (3 * 48, len(PROBES))
    assert prof.values.dtype == np.float32
    assert prof.widths == [48, 48, 48]
    assert prof.done.all()
    for j, pr in enumerate(PROBES):
        vals, *_ = direct(model, tok, pr.prompt)
        np.testing.assert_allclose(prof.values[:, j], expected_profile(vals), rtol=1e-5, atol=1e-6)


def test_special_and_template_tokens_excluded(loaded, tmp_path):
    model, tok = loaded
    prof = collect_profiles(model, tok, PROBES[:1], tmp_path / "run", model_key=KEY)
    _, content, ids, _ = direct(model, tok, PROBES[0].prompt)
    assert len(content) < len(ids)  # the template really adds tokens
    toks = prof.token_strings[0]
    assert len(toks) == len(ids)
    used = set(prof.top_pairs.token[prof.top_pairs.probe == 0].tolist())
    assert used and used <= set(content)
    # a value built over all tokens would differ from the content-only one
    vals_all = capture_all(model, tok, PROBES[0].prompt)
    assert not np.allclose(prof.values[:, 0], expected_profile(vals_all))


def capture_all(model, tok, prompt):
    ids, _ = prompt_token_roles(tok, prompt, chat_template=True)
    points = GatedMLPAdapter().capture_points(model)
    res = run_capture(model, ids, points, max_new_tokens=1, storage_dtype=torch.float32)
    return torch.cat([res.activations[p.layer] for p in points], dim=1).numpy()


def test_fewer_than_three_content_tokens_uses_mean(loaded, tmp_path):
    model, tok = loaded
    probe = PROBES[2]  # "hello": one content token
    vals, content, _, _ = direct(model, tok, probe.prompt)
    assert len(content) < 3
    prof = collect_profiles(model, tok, [probe], tmp_path / "run", model_key=KEY)
    np.testing.assert_allclose(prof.values[:, 0], np.abs(vals).mean(axis=0), rtol=1e-5, atol=1e-6)


def test_resume_matches_uninterrupted(loaded, tmp_path):
    model, tok = loaded
    full = collect_profiles(model, tok, PROBES, tmp_path / "full", model_key=KEY)

    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 2  # allow exactly two probes

    run = tmp_path / "part"
    part = collect_profiles(model, tok, PROBES, run, should_stop=stop, model_key=KEY)
    assert part.done.tolist() == [True, True, False, False, False]
    assert not part.complete

    seen = []
    again = collect_profiles(
        model, tok, PROBES, run, on_progress=lambda d, t: seen.append(d), model_key=KEY
    )
    assert again.done.all() and again.complete
    assert seen[0] == 2 and seen[-1] == len(PROBES)  # finished probes are not redone
    assert np.array_equal(again.values, full.values)
    assert np.array_equal(again.top_pairs.value, full.top_pairs.value)
    assert np.array_equal(again.top_pairs.probe, full.top_pairs.probe)
    assert np.array_equal(again.top_pairs.token, full.top_pairs.token)
    assert again.token_strings == full.token_strings


def test_done_persisted_across_processes(loaded, tmp_path):
    model, tok = loaded
    run = tmp_path / "run"
    n = {"n": 0}

    def stop():
        n["n"] += 1
        return n["n"] > 1

    collect_profiles(model, tok, PROBES, run, should_stop=stop, model_key=KEY)
    assert np.load(run / "checkpoint.npz")["done"].tolist() == [True, False, False, False, False]
    collect_profiles(model, tok, PROBES[:2] + PROBES[2:], run, model_key=KEY)
    assert np.load(run / "checkpoint.npz")["done"].all()


def test_changed_probe_set_restarts(loaded, tmp_path):
    model, tok = loaded
    run = tmp_path / "run"
    collect_profiles(model, tok, PROBES, run, model_key=KEY)
    other = collect_profiles(model, tok, PROBES[:2], run, model_key=KEY)
    assert other.values.shape[1] == 2 and other.done.all()


def test_top_pairs(loaded, tmp_path):
    model, tok = loaded
    many = [Probe(f"q-{i}", ("code",), PROBES[i % 5].prompt + " india" * (i % 3)) for i in range(9)]
    prof = collect_profiles(model, tok, many, tmp_path / "run", model_key=KEY)
    tp = prof.top_pairs
    assert tp.probe.shape == (3 * 48, 20)
    mags = np.abs(tp.value)
    filled = tp.probe >= 0
    for n in range(tp.probe.shape[0]):
        m = mags[n][filled[n]]
        assert len(m) <= 20
        assert np.all(m[:-1] >= m[1:])
        assert not filled[n][len(m) :].any()  # filled entries come first
    # the strongest pair per neuron equals the max |v| over all content tokens of all probes
    best = np.zeros(3 * 48, dtype=np.float32)
    for pr in many:
        vals, *_ = direct(model, tok, pr.prompt)
        best = np.maximum(best, np.abs(vals).max(axis=0))
    np.testing.assert_allclose(mags[:, 0], best, rtol=1e-5, atol=1e-6)
    assert prof.top_pairs.for_neuron(0)[0][2] == tp.value[0, 0]
    assert len(prof.token_strings) == len(many)


def test_prompt_without_content_tokens_is_silent(loaded, tmp_path):
    model, tok = loaded
    prof = collect_profiles(
        model, tok, [Probe("z-1", ("code",), "zzzz qqq")], tmp_path / "run", model_key=KEY
    )
    assert prof.done.all()
    assert not prof.values[:, 0].any()
    assert (prof.top_pairs.probe == -1).all()


def test_different_model_key_does_not_reuse(loaded, tmp_path):
    model, tok = loaded
    run = tmp_path / "run"
    first = collect_profiles(model, tok, PROBES, run, model_key="a@1:float32")
    old = np.array(first.values)
    seen = []
    second = collect_profiles(
        model, tok, PROBES, run, model_key="b@1:float32", on_progress=lambda d, t: seen.append(d)
    )
    assert seen[0] == 0  # nothing reused
    assert second.done.all()
    stale = tmp_path / "run.stale-1"
    assert stale.is_dir()
    assert np.array_equal(np.load(stale / "values.npy"), old)
    third = collect_profiles(model, tok, PROBES, run, model_key="c@1:float32")
    assert third.done.all()
    assert (tmp_path / "run.stale-2").is_dir()


def _partial(model, tok, run, n=2):
    c = {"n": 0}

    def stop():
        c["n"] += 1
        return c["n"] > n

    collect_profiles(model, tok, PROBES, run, should_stop=stop, model_key=KEY)


def _same(a, b):
    assert np.array_equal(a.values, b.values)
    assert np.array_equal(a.top_pairs.probe, b.top_pairs.probe)
    assert np.array_equal(a.top_pairs.token, b.top_pairs.token)
    assert np.array_equal(a.top_pairs.value, b.top_pairs.value)
    assert a.token_strings == b.token_strings
    assert a.done.all()


def test_corrupt_checkpoint_resumes(loaded, tmp_path):
    model, tok = loaded
    full = collect_profiles(model, tok, PROBES, tmp_path / "full", model_key=KEY)
    run = tmp_path / "run"
    _partial(model, tok, run)
    (run / "checkpoint.npz").write_bytes(b"PK garbage")
    _same(collect_profiles(model, tok, PROBES, run, model_key=KEY), full)


def test_truncated_checkpoint_resumes(loaded, tmp_path):
    model, tok = loaded
    full = collect_profiles(model, tok, PROBES, tmp_path / "full", model_key=KEY)
    run = tmp_path / "run"
    _partial(model, tok, run, n=3)
    raw = (run / "checkpoint.npz").read_bytes()
    (run / "checkpoint.npz").write_bytes(raw[: len(raw) // 2])  # tear the checkpoint
    _same(collect_profiles(model, tok, PROBES, run, model_key=KEY), full)


def test_corrupt_meta_resumes_fresh(loaded, tmp_path):
    model, tok = loaded
    full = collect_profiles(model, tok, PROBES, tmp_path / "full", model_key=KEY)
    run = tmp_path / "run"
    _partial(model, tok, run)
    (run / "meta.json").write_text("{not json")
    _same(collect_profiles(model, tok, PROBES, run, model_key=KEY), full)


@pytest.mark.parametrize("crash_at", [1, 3, 4])
def test_kill_between_array_writes_and_checkpoints(loaded, tmp_path, monkeypatch, crash_at):
    from neural_atlas.mapping import profiles as pm

    model, tok = loaded
    full = collect_profiles(model, tok, PROBES, tmp_path / "full", model_key=KEY)
    monkeypatch.setattr(pm, "CHECKPOINT_EVERY", 2)
    real = pm._merge

    def torn_merge(tp, j, tv, tt):
        if j == crash_at:
            real(tp, j, tv, tt)
            tp.value[:] = 123.0  # half-applied: value written, probe/token not
            raise KeyboardInterrupt("killed")
        real(tp, j, tv, tt)

    monkeypatch.setattr(pm, "_merge", torn_merge)
    run = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        collect_profiles(model, tok, PROBES, run, model_key=KEY)
    monkeypatch.setattr(pm, "_merge", real)
    _same(collect_profiles(model, tok, PROBES, run, model_key=KEY), full)


def test_missing_values_file_invalidates_checkpoint(loaded, tmp_path):
    model, tok = loaded
    full = collect_profiles(model, tok, PROBES, tmp_path / "full", model_key=KEY)
    run = tmp_path / "run"
    _partial(model, tok, run, n=3)
    (run / "values.npy").unlink()  # the checkpoint still marks 3 probes done
    seen = []
    again = collect_profiles(
        model, tok, PROBES, run, model_key=KEY, on_progress=lambda d, t: seen.append(d)
    )
    assert seen[0] == 0  # nothing trusted without the values it describes
    _same(again, full)
