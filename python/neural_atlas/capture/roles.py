"""Token roles for prompt tokens: special, template, content (generated is assigned later)."""

from __future__ import annotations

from typing import Any


def prompt_token_roles(
    tokenizer: Any, prompt: str, *, chat_template: bool
) -> tuple[list[int], list[str]]:
    """Return prompt ids and one role per id.

    Special ids always get ``special``. With a chat template, tokens whose character offsets
    lie inside the content span, found structurally from a sentinel render are ``content`` and the
    rest are ``template``. Without a template every non-special token is ``content``.
    """
    special = set(tokenizer.all_special_ids)
    if not chat_template:
        ids = [int(i) for i in tokenizer(prompt, add_special_tokens=True)["input_ids"]]
        return ids, ["special" if i in special else "content" for i in ids]

    if not getattr(tokenizer, "is_fast", True):
        raise ValueError("a fast tokenizer is required (character offset mapping unavailable)")

    def render(content: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
        )

    sentinel = "NATLAS"
    probe = render(sentinel)
    if probe.count(sentinel) != 1:
        raise ValueError("chat template must insert user content exactly once")
    prefix, suffix = probe.split(sentinel)
    text = render(prompt)
    if not (text.startswith(prefix) and text.endswith(suffix)) or len(text) < len(prefix) + len(
        suffix
    ):
        raise ValueError("chat template rendering is not a fixed prefix and suffix around content")
    start = len(prefix)
    end = len(text) - len(suffix)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = [int(i) for i in enc["input_ids"]]
    roles: list[str] = []
    for tid, (a, b) in zip(ids, enc["offset_mapping"], strict=True):
        if tid in special:
            roles.append("special")
        elif a >= start and b <= end and b > a:
            roles.append("content")
        else:
            roles.append("template")
    return ids, roles
