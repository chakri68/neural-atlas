import pytest
import torch
from transformers import (
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)


def _tiny(model_cls, config):
    torch.manual_seed(0)
    config._attn_implementation = "eager"
    model = model_cls(config).eval()
    # Random init gives near-uniform logits; scale the head so greedy choices are well separated.
    with torch.no_grad():
        model.lm_head.weight.mul_(20.0)
    return model


@pytest.fixture(scope="session")
def tiny_gemma():
    cfg = Gemma3TextConfig(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=256,
        sliding_window=8,
        tie_word_embeddings=False,
    )
    return _tiny(Gemma3ForCausalLM, cfg)


@pytest.fixture(scope="session")
def tiny_llama():
    cfg = LlamaConfig(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=40,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    return _tiny(LlamaForCausalLM, cfg)


def _tiny_qwen(model_cls, config_cls, **extra):
    cfg = config_cls(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=40,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        **extra,
    )
    return _tiny(model_cls, cfg)


@pytest.fixture(scope="session")
def tiny_qwen2():
    return _tiny_qwen(Qwen2ForCausalLM, Qwen2Config)


@pytest.fixture(scope="session")
def tiny_qwen3():
    return _tiny_qwen(Qwen3ForCausalLM, Qwen3Config, head_dim=16)


@pytest.fixture(params=["tiny_gemma", "tiny_llama", "tiny_qwen2", "tiny_qwen3"])
def tiny_model(request):
    return request.getfixturevalue(request.param)


PROMPT = [2, 17, 33, 5, 61, 8, 44, 12, 9, 70]


@pytest.fixture(autouse=True)
def _fresh_model_files():
    """The lab's config/tokenizer cache is process-wide: start every test with it empty."""
    from neural_atlas.server.loader import model_files

    model_files.clear()
    yield
    model_files.clear()
