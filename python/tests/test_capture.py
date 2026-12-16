import pytest
import torch
from transformers import LlamaConfig

from neural_atlas.adapters.base import MLP_INTERMEDIATE, UnsupportedModelError
from neural_atlas.adapters.gated_mlp import GatedMLPAdapter
from neural_atlas.capture.generate import run_capture
from neural_atlas.capture.recorder import ActivationRecorder

from .conftest import PROMPT

ADAPTER = GatedMLPAdapter()


def capture(model, n=6, storage=torch.float32, prompt=PROMPT):
    return run_capture(
        model,
        prompt,
        ADAPTER.capture_points(model),
        max_new_tokens=n,
        storage_dtype=storage,
    )


def test_capture_points_cover_every_layer(tiny_model):
    cfg = tiny_model.config
    points = ADAPTER.capture_points(tiny_model)
    assert [p.layer for p in points] == list(range(cfg.num_hidden_layers))
    assert all(p.width == cfg.intermediate_size for p in points)
    assert all(p.kind == MLP_INTERMEDIATE for p in points)
    assert points[0].module_path == "model.layers.0.mlp.down_proj"


def test_unsupported_model_type_is_rejected():
    cfg = LlamaConfig()
    cfg.model_type = "mixtral"
    assert not ADAPTER.supports(cfg)

    class Fake(torch.nn.Module):
        config = cfg

    with pytest.raises(UnsupportedModelError):
        ADAPTER.capture_points(Fake())


def test_hook_values_equal_gated_mlp_computation(tiny_model):
    """The captured vector is act(gate(x)) * up(x), observed in the same forward pass."""
    points = ADAPTER.capture_points(tiny_model)
    layers = tiny_model.model.layers
    direct = {}

    def oracle(i):
        def hook(mlp, args):
            x = args[0]
            direct[i] = (mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x))[0].float()

        return hook

    handles = [layer.mlp.register_forward_pre_hook(oracle(i)) for i, layer in enumerate(layers)]
    try:
        with torch.inference_mode(), ActivationRecorder(points, torch.float32) as rec:
            rec.begin_event(list(range(len(PROMPT))))
            tiny_model(input_ids=torch.tensor([PROMPT]))
    finally:
        for h in handles:
            h.remove()
    for i in range(len(layers)):
        _, vals = rec.layer_values(i)
        torch.testing.assert_close(vals, direct[i], rtol=0, atol=1e-6)


def test_hooks_do_not_change_logits(tiny_model):
    ids = torch.tensor([PROMPT])
    with torch.inference_mode():
        plain = tiny_model(input_ids=ids).logits
        with ActivationRecorder(ADAPTER.capture_points(tiny_model)) as rec:
            rec.begin_event(list(range(len(PROMPT))))
            hooked = tiny_model(input_ids=ids).logits
    assert torch.equal(plain, hooked)


def test_greedy_output_matches_transformers_generate(tiny_model):
    n = 8
    result = capture(tiny_model, n=n)
    with torch.inference_mode():
        ref = tiny_model.generate(
            torch.tensor([PROMPT]),
            max_new_tokens=n,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )[0].tolist()
    assert [t.token_id for t in result.tokens] == ref


def test_cached_decode_activations_match_full_forward(tiny_model):
    """Position mapping check: KV-cached capture equals one uncached pass over the same tokens."""
    result = capture(tiny_model, n=6)
    processed = [t.token_id for t in result.tokens if t.recorded]
    points = ADAPTER.capture_points(tiny_model)
    with torch.inference_mode(), ActivationRecorder(points, torch.float32) as rec:
        rec.begin_event(list(range(len(processed))))
        tiny_model(input_ids=torch.tensor([processed]))
    for p in points:
        _, full = rec.layer_values(p.layer)
        torch.testing.assert_close(result.activations[p.layer], full, rtol=1e-4, atol=1e-5)


def test_final_emitted_token_is_not_recorded(tiny_model):
    n = 5
    result = capture(tiny_model, n=n)
    assert len(result.tokens) == len(PROMPT) + n
    assert [t.recorded for t in result.tokens] == [True] * (len(result.tokens) - 1) + [False]
    assert result.positions == list(range(len(result.tokens) - 1))
    for vals in result.activations.values():
        assert vals.shape[0] == len(result.tokens) - 1


def test_events_follow_prefill_then_decode(tiny_model):
    n = 4
    result = capture(tiny_model, n=n)
    ev = result.events
    assert len(ev) == n
    assert ev[0].phase == "prefill" and ev[0].query_positions == list(range(len(PROMPT)))
    assert [e.phase for e in ev[1:]] == ["decode"] * (n - 1)
    for e in ev[1:]:
        assert len(e.query_positions) == 1
    for e in ev:
        assert e.predicted_position == e.query_positions[-1] + 1
        assert result.tokens[e.predicted_position].token_id == e.emitted_token_id
        assert e.emitted_token_id == e.top_k_ids[0]


def test_stops_at_eos_and_eos_is_last_unrecorded_token(tiny_model):
    first = capture(tiny_model, n=3)
    eos = first.tokens[len(PROMPT) + 1].token_id  # second generated token
    result = run_capture(
        tiny_model,
        PROMPT,
        ADAPTER.capture_points(tiny_model),
        max_new_tokens=50,
        eos_token_ids={eos},
        storage_dtype=torch.float32,
    )
    assert result.stop_reason == "eos"
    assert result.tokens[-1].token_id == eos and not result.tokens[-1].recorded


def test_hooks_removed_after_error(tiny_model):
    points = ADAPTER.capture_points(tiny_model)
    with (
        pytest.raises(RuntimeError, match="begin_event"),
        torch.inference_mode(),
        ActivationRecorder(points),
    ):
        tiny_model(input_ids=torch.tensor([PROMPT]))  # no begin_event -> hook raises
    assert all(len(p.module._forward_pre_hooks) == 0 for p in points)


def test_fp16_storage_tracks_range(tiny_model):
    result = capture(tiny_model, n=3, storage=torch.float16)
    for layer, vals in result.activations.items():
        assert vals.dtype == torch.float16
        assert result.layer_stats[layer]["fp16_overflow"] is False
        assert result.layer_stats[layer]["nonfinite"] == 0


def test_empty_prompt_rejected(tiny_model):
    with pytest.raises(ValueError):
        capture(tiny_model, prompt=[])
