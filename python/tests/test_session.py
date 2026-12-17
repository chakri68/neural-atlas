import tempfile
import zipfile
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from neural_atlas.capture.session import (
    Cancelled,
    CaptureRequest,
    PromptTooLong,
    capture_to_file,
    estimate,
)
from neural_atlas.cli import CaptureSummary, load_model
from neural_atlas.natlas.reader import open_natlas
from neural_atlas.natlas.testing import save_tiny_model
from neural_atlas.natlas.validate import validate_natlas

PROMPT = "what is the capital of india"


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return save_tiny_model(tmp_path_factory.mktemp("tiny"))


@pytest.fixture(scope="module")
def loaded(tiny_dir):
    return load_model(str(tiny_dir), None, "float32")


def run(loaded, tmp_path, req=None, **kw):
    model, tok = loaded
    return capture_to_file(
        model,
        tok,
        req or CaptureRequest(PROMPT, max_new_tokens=6),
        out=tmp_path / "o.natlas",
        model_id="tiny",
        revision=None,
        dtype="float32",
        device="cpu",
        **kw,
    )


def test_tiny_tokenizer_offline(tiny_dir, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    tok = AutoTokenizer.from_pretrained(tiny_dir)
    assert len(tok) == 97
    ids = tok(PROMPT, add_special_tokens=False)["input_ids"]
    assert tok.unk_token_id not in ids
    assert tok("zzzz qqq", add_special_tokens=False)["input_ids"] == [tok.unk_token_id] * 2


def test_hook_transparency_on_reloaded_model(loaded, tmp_path):
    model, tok = loaded
    summary = run(loaded, tmp_path, CaptureRequest(PROMPT, max_new_tokens=6, raw=True))
    assert isinstance(summary, CaptureSummary)
    ids = tok(PROMPT)["input_ids"]
    plain = list(ids)
    eos = {tok.eos_token_id}
    with torch.inference_mode():
        for _ in range(6):
            nxt = int(model(input_ids=torch.tensor([plain])).logits[0, -1].argmax())
            plain.append(nxt)
            if nxt in eos:
                break
    arc = open_natlas(summary.out)
    assert [t["token_id"] for t in arc.tokens] == plain


def test_event_order(loaded, tmp_path):
    events = []
    summary = run(loaded, tmp_path, on_event=events.append)
    assert isinstance(summary, CaptureSummary)
    seq = [(e["type"], e.get("state")) for e in events if e["type"] == "phase"]
    assert seq == [("phase", "prefill"), ("phase", "decoding"), ("phase", "finalizing")]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "phase" and events[0]["state"] == "prefill"
    assert events[-1] == {"type": "phase", "state": "finalizing"}
    tokens = [e for e in events if e["type"] == "token"]
    assert [t["position"] for t in tokens] == list(range(len(tokens)))
    assert len(tokens) == summary.n_tokens
    recorded = open_natlas(summary.out).tokens
    assert [t["token_id"] for t in tokens] == [t["token_id"] for t in recorded]
    assert [t["piece"] for t in tokens] == [t["piece"] for t in recorded]
    n = summary.n_prompt
    assert all(t["phase"] == "prompt" for t in tokens[:n])
    assert all(t["phase"] == "generated" for t in tokens[n:])
    decoding_at = events.index({"type": "phase", "state": "decoding"})
    assert sum(1 for e in events[:decoding_at] if e["type"] == "token") == n
    assert not any(e["type"] == "phase" and e["state"] == "loading" for e in events)
    progress = [e for e in events if e["type"] == "progress"]
    assert [p["done"] for p in progress] == list(range(1, len(progress) + 1))
    assert validate_natlas(summary.out) == []


def test_cancel_discards_everything(loaded, tmp_path):
    count = {"n": 0}

    def on_event(e):
        if e["type"] == "token" and e["phase"] == "generated":
            count["n"] += 1

    result = run(
        loaded,
        tmp_path,
        CaptureRequest(PROMPT, max_new_tokens=12),
        on_event=on_event,
        should_stop=lambda: count["n"] >= 2,
    )
    assert isinstance(result, Cancelled)
    assert result.generated == 2
    assert list(tmp_path.iterdir()) == []


def test_cancel_before_first_forward(loaded, tmp_path):
    result = run(loaded, tmp_path, should_stop=lambda: True)
    assert isinstance(result, Cancelled)
    assert list(tmp_path.iterdir()) == []


def _chunk_dtypes(path):
    arc = open_natlas(path)
    return {c["dtype"] for c in arc.tensor_index["chunks"]}


def test_detailed_profile_writes_float32(loaded, tmp_path):
    summary = run(loaded, tmp_path, CaptureRequest(PROMPT, max_new_tokens=4, profile="detailed"))
    assert _chunk_dtypes(summary.out) == {"float32"}
    assert open_natlas(summary.out).manifest["capture"]["storage_dtype"] == "float32"
    assert open_natlas(summary.out).manifest["runtime"]["device"] == "cpu"


def test_standard_profile_writes_float16(loaded, tmp_path):
    summary = run(loaded, tmp_path)
    assert _chunk_dtypes(summary.out) == {"float16"}


@pytest.mark.parametrize("profile", ["standard", "detailed"])
def test_estimate_matches_actual_bytes(loaded, tmp_path, profile):
    model, tok = loaded
    # Large head scale in the fixture means EOS is never hit before max_new_tokens.
    req = CaptureRequest(PROMPT, max_new_tokens=5, profile=profile)
    est = estimate(model.config, tok, req)
    summary = run(loaded, tmp_path, req)
    assert summary.stop_reason == "max_new_tokens"
    arc = open_natlas(summary.out)
    assert est.max_positions == summary.n_tokens - 1
    assert est.prompt_tokens == summary.n_prompt
    actual = [0] * len(est.per_layer_bytes)
    with zipfile.ZipFile(summary.out) as z:
        for c in arc.tensor_index["chunks"]:
            with tempfile.TemporaryDirectory() as d:
                z.extract(c["entry"], d)
                t = load_file(f"{d}/{c['entry']}")["values"]
            actual[c["layer"]] += t.numel() * t.element_size()
    assert est.per_layer_bytes == actual
    assert est.total_bytes == sum(actual) == sum(est.per_layer_bytes)
    assert est.max_layer_bytes == max(actual)


def test_prompt_too_long_before_any_forward(loaded, tmp_path, monkeypatch):
    model, _ = loaded

    def boom(self, *a, **k):
        raise AssertionError("forward must not run")

    monkeypatch.setattr(type(model), "forward", boom)
    with pytest.raises(PromptTooLong) as e:
        run(loaded, tmp_path, CaptureRequest(PROMPT, max_prompt_tokens=3))
    assert e.value.limit == 3 and e.value.n > 3
    assert list(tmp_path.iterdir()) == []


def test_decoding_phase_starts_after_prefill_forward(loaded, tmp_path, monkeypatch):
    model, _ = loaded
    events = []
    seen = []
    original = type(model).forward

    def spy(self, *a, **k):
        phases = [e["state"] for e in events if e["type"] == "phase"]
        seen.append(phases[-1])
        return original(self, *a, **k)

    monkeypatch.setattr(type(model), "forward", spy)
    run(loaded, tmp_path, on_event=events.append)
    assert seen[0] == "prefill"
    assert set(seen[1:]) == {"decoding"}


def test_on_event_error_mid_decode_leaves_nothing(loaded, tmp_path):
    n = {"gen": 0}

    def boom(e):
        if e["type"] == "token" and e["phase"] == "generated":
            n["gen"] += 1
            if n["gen"] == 2:
                raise RuntimeError("listener failed")

    with pytest.raises(RuntimeError, match="listener failed"):
        run(loaded, tmp_path, CaptureRequest(PROMPT, max_new_tokens=8), on_event=boom)
    assert list(tmp_path.iterdir()) == []


def _cfg(**kw):
    base = {"num_hidden_layers": 3}
    return SimpleNamespace(**{**base, **kw})


def test_estimate_per_layer_width_list(loaded):
    _, tok = loaded
    req = CaptureRequest(PROMPT, max_new_tokens=5)
    est = estimate(_cfg(intermediate_size=[10, 20, 30]), tok, req)
    unit = est.max_positions * 2
    assert est.per_layer_bytes == [unit * 10, unit * 20, unit * 30]
    assert est.max_layer_bytes == unit * 30
    assert est.total_bytes == unit * 60


def test_estimate_uses_text_config(loaded):
    _, tok = loaded
    req = CaptureRequest(PROMPT, max_new_tokens=5)
    cfg = SimpleNamespace(text_config=_cfg(intermediate_size=7))
    est = estimate(cfg, tok, req)
    assert est.total_bytes == est.max_positions * 7 * 3 * 2


@pytest.mark.parametrize("bad", [[1, 2], None, "48", 0, [1, 2, "x"], True])
def test_estimate_rejects_bad_widths(loaded, bad):
    _, tok = loaded
    with pytest.raises(ValueError, match="intermediate_size"):
        estimate(_cfg(intermediate_size=bad), tok, CaptureRequest(PROMPT))


def test_save_tiny_model_is_deterministic(tmp_path):
    a = save_tiny_model(tmp_path / "a")
    b = save_tiny_model(tmp_path / "b")
    for name in ("model.safetensors", "tokenizer.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_save_tiny_model_keeps_global_rng(tmp_path):
    torch.manual_seed(123)
    expect = torch.rand(3)
    torch.manual_seed(123)
    save_tiny_model(tmp_path / "m")
    assert torch.equal(torch.rand(3), expect)


def test_load_model_never_trusts_remote_code_for_the_tokenizer(tiny_dir, monkeypatch):
    import transformers

    seen = []
    real = transformers.AutoTokenizer.from_pretrained

    def spy(*a, **kw):
        seen.append(kw)
        return real(*a, **kw)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", spy)
    load_model(str(tiny_dir), None, "float32")
    assert seen and seen[0].get("trust_remote_code") is False


def test_supplied_revision_skips_the_hub_lookup(loaded, tmp_path, monkeypatch):
    from neural_atlas.capture import session
    from neural_atlas.natlas.reader import open_natlas

    def no_lookup(*a, **kw):
        raise AssertionError("the hub must not be consulted for a resolved revision")

    monkeypatch.setattr(session, "resolve_revision", no_lookup)
    summary = run(loaded, tmp_path, revision_resolved=True)
    assert open_natlas(summary.out).manifest["model"]["revision"] is None
