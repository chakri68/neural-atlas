import pytest
from transformers import AutoTokenizer

from neural_atlas.adapters.gated_mlp import GatedMLPAdapter
from neural_atlas.capture.generate import run_capture
from neural_atlas.capture.roles import prompt_token_roles

pytestmark = pytest.mark.network

TOKENIZER_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="module")
def tok():
    try:
        return AutoTokenizer.from_pretrained(TOKENIZER_ID)
    except OSError as exc:  # download failure
        pytest.skip(f"tokenizer unavailable: {exc}")


def test_template_roles(tok):
    prompt = "What is the capital of India?"
    ids, roles = prompt_token_roles(tok, prompt, chat_template=True)
    assert len(ids) == len(roles)
    content = [i for i, r in zip(ids, roles, strict=True) if r == "content"]
    assert tok.decode(content) == prompt
    assert set(roles) <= {"content", "template", "special"}
    assert "template" in roles


def test_content_equal_to_template_word(tok):
    ids, roles = prompt_token_roles(tok, "user", chat_template=True)
    content_idx = [i for i, r in enumerate(roles) if r == "content"]
    assert len(content_idx) == 1
    assert tok.decode([ids[content_idx[0]]]) == "user"
    # the content is the final "user" token before the generation prompt
    user_idx = [i for i, t in enumerate(ids) if tok.decode([t]) == "user"]
    assert content_idx[0] == user_idx[-1]
    assert roles[user_idx[0]] != "content"


def test_raw_mode_all_content_except_special(tok):
    ids, roles = prompt_token_roles(tok, "Hello there", chat_template=False)
    special = set(tok.all_special_ids)
    assert len(ids) == len(roles)
    for t, r in zip(ids, roles, strict=True):
        assert r == ("special" if t in special else "content")


def test_generated_tokens_get_generated_role(tiny_gemma):
    model = tiny_gemma
    points = GatedMLPAdapter().capture_points(model)
    base = run_capture(model, [3, 5, 7], points, max_new_tokens=3)
    last = base.tokens[-1].token_id
    result = run_capture(model, [3, 5, 7], points, max_new_tokens=3, prompt_roles=["content"] * 3)
    assert [t.role for t in result.tokens[:3]] == ["content"] * 3
    assert result.tokens[-1].role == "generated"
    special = run_capture(model, [3, 5, 7], points, max_new_tokens=3, special_ids={last})
    assert special.tokens[-1].role == "special"


def test_content_word_also_in_suffix(tok):
    ids, roles = prompt_token_roles(tok, "assistant", chat_template=True)
    content = [i for i, r in zip(ids, roles, strict=True) if r == "content"]
    assert tok.decode(content) == "assistant"
    assert roles[-1] != "content"


def test_whitespace_padded_prompt_does_not_raise(tok):
    ids, roles = prompt_token_roles(tok, "  hi  ", chat_template=True)
    assert len(ids) == len(roles)
    assert "content" in roles
    assert "template" in roles
