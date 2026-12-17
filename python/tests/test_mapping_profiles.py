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
    prof = collect_profiles(model, tok, PROBES, tmp_path / "run")
    assert prof.values.shape == (3 * 48, len(PROBES))
    assert prof.values.dtype == np.float32
    assert prof.widths == [48, 48, 48]
    assert prof.done.all()
    for j, pr in enumerate(PROBES):
        vals, *_ = direct(model, tok, pr.prompt)
        np.testing.assert_allclose(prof.values[:, j], expected_profile(vals), rtol=1e-5, atol=1e-6)


def test_special_and_template_tokens_excluded(loaded, tmp_path):
    model, tok = loaded
    prof = collect_profiles(model, tok, PROBES[:1], tmp_path / "run")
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
    prof = collect_profiles(model, tok, [probe], tmp_path / "run")
    np.testing.assert_allclose(prof.values[:, 0], np.abs(vals).mean(axis=0), rtol=1e-5, atol=1e-6)


def test_resume_matches_uninterrupted(loaded, tmp_path):
    model, tok = loaded
    full = collect_profiles(model, tok, PROBES, tmp_path / "full")

    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 2  # allow exactly two probes

    run = tmp_path / "part"
    part = collect_profiles(model, tok, PROBES, run, should_stop=stop)
    assert part.done.tolist() == [True, True, False, False, False]
    assert not part.complete

    seen = []
    again = collect_profiles(model, tok, PROBES, run, on_progress=lambda d, t: seen.append(d))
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
    collect_profiles(model, tok, PROBES, run, should_stop=lambda: True)
    assert not np.load(run / "done.npy").any()
    collect_profiles(model, tok, PROBES[:2] + PROBES[2:], run)
    assert np.load(run / "done.npy").all()


def test_changed_probe_set_restarts(loaded, tmp_path):
    model, tok = loaded
    run = tmp_path / "run"
    collect_profiles(model, tok, PROBES, run)
    other = collect_profiles(model, tok, PROBES[:2], run)
    assert other.values.shape[1] == 2 and other.done.all()


def test_top_pairs(loaded, tmp_path):
    model, tok = loaded
    many = [Probe(f"q-{i}", ("code",), PROBES[i % 5].prompt + " india" * (i % 3)) for i in range(9)]
    prof = collect_profiles(model, tok, many, tmp_path / "run")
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
    prof = collect_profiles(model, tok, [Probe("z-1", ("code",), "zzzz qqq")], tmp_path / "run")
    assert prof.done.all()
    assert not prof.values[:, 0].any()
    assert (prof.top_pairs.probe == -1).all()
