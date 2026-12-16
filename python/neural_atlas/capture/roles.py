"""Token roles for prompt tokens: special, template, content (generated is assigned later)."""

from __future__ import annotations

from typing import Any


def prompt_token_roles(
    tokenizer: Any, prompt: str, *, chat_template: bool
) -> tuple[list[int], list[str]]:
    """Return prompt ids and one role per id.

    Special ids always get ``special``. With a chat template, tokens whose character offsets
    lie inside the last occurrence of ``prompt`` in the rendered text are ``content`` and the
    rest are ``template``. Without a template every non-special token is ``content``.
    """
    special = set(tokenizer.all_special_ids)
    if not chat_template:
        ids = [int(i) for i in tokenizer(prompt, add_special_tokens=True)["input_ids"]]
        return ids, ["special" if i in special else "content" for i in ids]

    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
    )
    start = text.rfind(prompt) if prompt else -1
    if start < 0:
        raise ValueError("prompt content not found in rendered chat template")
    end = start + len(prompt)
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
