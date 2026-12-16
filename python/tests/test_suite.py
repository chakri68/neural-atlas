import json
import re
from pathlib import Path

import pytest

from neural_atlas.capture.suite import load_suite, run_suite

SUITE = Path(__file__).resolve().parent.parent / "prompts" / "gemma-suite.json"


def test_load_suite_validates(tmp_path):
    prompts = load_suite(SUITE)
    assert len(prompts) == 10
    assert len({p.id for p in prompts}) == 10

    dup = tmp_path / "dup.json"
    dup.write_text(json.dumps([{"id": "a", "category": "x", "prompt": "hi"}] * 2))
    with pytest.raises(ValueError):
        load_suite(dup)

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"id": "Bad Id", "category": "x", "prompt": "hi"}]))
    with pytest.raises(ValueError):
        load_suite(bad)

    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps([{"id": "a", "category": "x", "prompt": "  "}]))
    with pytest.raises(ValueError):
        load_suite(empty)


class FakeTokenizer:
    chat_template = "x"
    eos_token_id = None

    all_special_ids = ()

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        assert not tokenize
        return "<u> " + messages[0]["content"]

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True):
        words = list(re.finditer(r"\S+", text))
        out = {"input_ids": [2 + i for i in range(len(words))]}
        if return_offsets_mapping:
            out["offset_mapping"] = [m.span() for m in words]
        return out

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{i}" for i in ids)


def test_run_suite_skips_existing_and_too_long(tiny_gemma, tmp_path):
    from neural_atlas.capture.suite import SuitePrompt

    prompts = [
        SuitePrompt("a", "x", "one two three"),
        SuitePrompt("b", "x", " ".join(["w"] * 300)),
        SuitePrompt("c", "x", "four five six"),
    ]
    kwargs = {
        "max_new_tokens": 3,
        "max_prompt_tokens": 256,
        "storage": "float16",
        "raw": False,
        "model_id": "tiny",
        "revision": None,
        "dtype": "float32",
    }
    out = tmp_path / "suite"
    first = run_suite(tiny_gemma, FakeTokenizer(), prompts, out, **kwargs)
    assert first == {"a": "captured", "b": "skipped-too-long", "c": "captured"}
    second = run_suite(tiny_gemma, FakeTokenizer(), prompts, out, **kwargs)
    assert second["a"] == "skipped-existing"
    assert second["c"] == "skipped-existing"
    assert (out / "a.natlas").is_file() and not (out / "b.natlas").exists()
    summary = json.loads((out / "suite-summary.json").read_text())
    assert {p["id"] for p in summary["prompts"]} == {"a", "b", "c"}


def _suite_setup():
    from neural_atlas.capture.suite import SuitePrompt

    prompts = [SuitePrompt("a", "x", "one two three"), SuitePrompt("c", "x", "four five six")]
    kwargs = {
        "max_new_tokens": 3,
        "max_prompt_tokens": 256,
        "storage": "float16",
        "raw": False,
        "model_id": "tiny",
        "revision": None,
        "dtype": "float32",
    }
    return prompts, kwargs


def test_corrupt_summary_does_not_break_rerun(tiny_gemma, tmp_path):
    prompts, kwargs = _suite_setup()
    out = tmp_path / "suite"
    run_suite(tiny_gemma, FakeTokenizer(), prompts, out, **kwargs)
    (out / "suite-summary.json").write_text('{"prompts": [{"id": "a"')
    second = run_suite(tiny_gemma, FakeTokenizer(), prompts, out, **kwargs)
    assert second == {"a": "skipped-existing", "c": "skipped-existing"}
    json.loads((out / "suite-summary.json").read_text())


def test_rerun_without_summary_recovers_details_from_manifest(tiny_gemma, tmp_path):
    prompts, kwargs = _suite_setup()
    out = tmp_path / "suite"
    run_suite(tiny_gemma, FakeTokenizer(), prompts, out, **kwargs)
    original = {p["id"]: p for p in json.loads((out / "suite-summary.json").read_text())["prompts"]}
    (out / "suite-summary.json").unlink()
    run_suite(tiny_gemma, FakeTokenizer(), prompts, out, **kwargs)
    again = {p["id"]: p for p in json.loads((out / "suite-summary.json").read_text())["prompts"]}
    for pid in ("a", "c"):
        assert again[pid]["status"] == "skipped-existing"
        for key in ("n_tokens", "n_prompt", "stop_reason", "answer"):
            assert again[pid][key] == original[pid][key]
