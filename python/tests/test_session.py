import pytest
import torch
from safetensors.torch import load_file

from neural_atlas.adapters.gated_mlp import GatedMLPAdapter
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


def test_tiny_tokenizer_offline(tiny_dir):
    from transformers import AutoTokenizer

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
    total = 0
    import zipfile

    with zipfile.ZipFile(summary.out) as z:
        for c in arc.tensor_index["chunks"]:
            import tempfile

            with tempfile.TemporaryDirectory() as d:
                z.extract(c["entry"], d)
                t = load_file(f"{d}/{c['entry']}")["values"]
            total += t.numel() * t.element_size()
    assert est.total_bytes == total
    n_layers = len(GatedMLPAdapter().capture_points(model))
    assert est.per_layer_bytes * n_layers == est.total_bytes


def test_prompt_too_long_before_any_forward(loaded, tmp_path, monkeypatch):
    model, _ = loaded

    def boom(self, *a, **k):
        raise AssertionError("forward must not run")

    monkeypatch.setattr(type(model), "forward", boom)
    with pytest.raises(PromptTooLong) as e:
        run(loaded, tmp_path, CaptureRequest(PROMPT, max_prompt_tokens=3))
    assert e.value.limit == 3 and e.value.n > 3
    assert list(tmp_path.iterdir()) == []
