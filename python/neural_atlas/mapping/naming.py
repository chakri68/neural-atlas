"""Part statistics and auto names (spec "Part statistics" and "Auto names").

Names are guesses from the probe prompts that light a part most; they make no causal claim.
Tags only name parts, they never shape the clusters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .probes import Probe
from .profiles import TopPairs

LIFT_MIN = 0.5
LIFT_RATIO = 1.5
TOP_PROMPTS = 8
TOP_TOKENS = 12
TOKEN_MIN_COUNT = 3
TEXT_MAX = 200  # schema cap for auto_name and each top token
FIRES_MAX = 3
QUIET = "Quiet"
NO_PATTERN = "no clear pattern"

PHRASES = {
    "arithmetic": "numbers and arithmetic",
    "code": "programming code",
    "geography": "places and geography",
    "french": "French text",
    "spanish": "Spanish text",
    "emotion": "feelings and emotion",
    "dates-time": "dates and time",
    "lists-formatting": "lists and formatting",
    "science": "science",
    "dialogue": "dialogue and conversation",
    "names-people": "people's names",
}

_WORD_MARKS = "\u2581\u0120"  # SentencePiece "▁" and byte-level BPE "Ġ" word starts


def _phrase(tag: str) -> str:
    return PHRASES.get(tag, tag)


def _ranked(tag_lift: Mapping[str, float]) -> list[tuple[str, float]]:
    return sorted(tag_lift.items(), key=lambda kv: (-kv[1], kv[0]))


def _quoted(tokens: Sequence[str]) -> list[str]:
    return [f"'{t}'" for t in tokens[:FIRES_MAX]]


def auto_name(
    tag_lift: Mapping[str, float], top_tokens: Sequence[str], *, quiet: bool = False
) -> str:
    """The spec's naming rules, in order:

    1. Quiet is always ``Quiet``.
    2. The top tag's phrase if its lift is >= 0.5 and >= 1.5x the second tag's lift.
    3. ``"A + B"`` (phrases) if the top two tags both have lift >= 0.5.
    4. ``tokens: 'x', 'y', 'z'`` from the top tokens.
    """
    if quiet:
        return QUIET
    return _name(tag_lift, top_tokens)[:TEXT_MAX]


def _name(tag_lift: Mapping[str, float], top_tokens: Sequence[str]) -> str:
    ranked = _ranked(tag_lift)
    if ranked:
        (t1, l1) = ranked[0]
        l2 = ranked[1][1] if len(ranked) > 1 else None
        if l1 >= LIFT_MIN and (l2 is None or l1 >= LIFT_RATIO * l2):
            return _phrase(t1)
        if l2 is not None and l1 >= LIFT_MIN and l2 >= LIFT_MIN:
            return f"{_phrase(t1)} + {_phrase(ranked[1][0])}"
    if top_tokens:
        return "tokens: " + ", ".join(_quoted(top_tokens))
    return NO_PATTERN


def fires_most_on(
    tag_lift: Mapping[str, float], top_tokens: Sequence[str], *, quiet: bool = False
) -> list[str]:
    """Up to 3 tags with lift >= 0.5, strongest first; else up to 3 quoted top tokens.
    The Quiet part fires on nothing: ``[]``."""
    if quiet:
        return []
    tags = [t for t, v in _ranked(tag_lift) if v >= LIFT_MIN][:FIRES_MAX]
    return tags if tags else _quoted(top_tokens)


def _clean(piece: str) -> str:
    return piece.lstrip(_WORD_MARKS).strip()


def _r(x: float) -> float:
    """Round stored floats so the file is short and byte-stable."""
    v = round(float(x), 4)
    return 0.0 if v == 0 else v


def part_stats(
    part: np.ndarray,
    n_parts: int,
    z: np.ndarray,
    widths: Sequence[int],
    probes: Sequence[Probe],
    top_pairs: TopPairs,
    token_strings: Sequence[Sequence[str]],
) -> list[dict]:
    """Per part: ``id``, ``size``, ``blocks`` (members per layer), ``tag_lift`` (mean part
    response over a tag's prompts minus the mean over all prompts; the response is the members'
    mean normalised profile), ``top_prompts`` (top 8 by response, ties in probe order; none when
    the response is all zero) and ``top_tokens``: of the token strings seen at least 3 times in
    the members' top (prompt, token) pairs, the 12 with the highest lift
    ``(count / part_total) / (overall / grand_total)`` against every neuron's top pairs, ties by
    count then alphabetically; each truncated to 200 characters."""
    part = np.asarray(part)
    p = z.shape[1]
    layer_of = np.repeat(np.arange(len(widths)), widths)
    tags = sorted({t for pr in probes for t in pr.tags})
    tag_masks = {t: np.array([t in pr.tags for pr in probes]) for t in tags}

    # token string ids for every (probe, position), so pair counting is one bincount per part
    offsets = np.zeros(len(token_strings) + 1, np.int64)
    offsets[1:] = np.cumsum([len(t) for t in token_strings])
    vocab: dict[str, int] = {}
    sid = np.full(int(offsets[-1]) + 1, -1, np.int64)  # last slot: "no token"
    for j, pieces in enumerate(token_strings):
        for i, piece in enumerate(pieces):
            text = _clean(piece)
            if text:
                sid[offsets[j] + i] = vocab.setdefault(text, len(vocab))
    words = np.array(sorted(vocab, key=vocab.__getitem__), dtype=object)
    pr_ = top_pairs.probe
    valid = (pr_ >= 0) & (top_pairs.token >= 0)
    flat_index = np.where(valid, offsets[np.clip(pr_, 0, None)] + top_pairs.token, offsets[-1])
    pair_sid = sid[flat_index]  # [n, TOP_N], -1 where empty or blank
    every = pair_sid[pair_sid >= 0]
    overall_counts = np.bincount(every, minlength=len(vocab)).astype(np.float64)
    grand_total = float(every.size)

    out = []
    for c in range(n_parts):
        members = np.flatnonzero(part == c)
        size = int(members.size)
        blocks = np.bincount(layer_of[members], minlength=len(widths)).tolist()
        if size:
            resp = z[members].mean(axis=0, dtype=np.float64)
        else:
            resp = np.zeros(p)
        overall = resp.mean() if p else 0.0
        lift = {t: _r(resp[m].mean() - overall) for t, m in tag_masks.items() if m.any()}
        top_prompts = []
        if np.any(resp != 0):
            order = np.argsort(-resp, kind="stable")[:TOP_PROMPTS]
            top_prompts = [
                {"id": probes[j].id, "prompt": probes[j].prompt, "score": _r(resp[j])}
                for j in order
            ]
        ids = pair_sid[members].reshape(-1)
        ids = ids[ids >= 0]
        top_tokens: list[str] = []
        if ids.size:
            counts = np.bincount(ids, minlength=len(vocab))
            part_total = float(ids.size)
            used = np.flatnonzero(counts >= TOKEN_MIN_COUNT)
            tok_lift = (counts[used] / part_total) / (overall_counts[used] / grand_total)
            ranked = sorted(
                zip(used.tolist(), tok_lift.tolist(), strict=True),
                key=lambda sl: (-sl[1], -counts[sl[0]], words[sl[0]]),
            )
            top_tokens = [str(words[s])[:TEXT_MAX] for s, _ in ranked[:TOP_TOKENS]]
        out.append(
            {
                "id": c,
                "size": size,
                "blocks": blocks,
                "tag_lift": lift,
                "top_prompts": top_prompts,
                "top_tokens": top_tokens,
            }
        )
    return out
