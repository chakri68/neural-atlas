import numpy as np
import pytest

from neural_atlas.mapping.naming import PHRASES, auto_name, fires_most_on, part_stats
from neural_atlas.mapping.probes import Probe
from neural_atlas.mapping.profiles import TOP_N, TopPairs

TAGS = (
    "arithmetic", "code", "geography", "french", "spanish", "emotion",
    "dates-time", "lists-formatting", "science", "dialogue", "names-people",
)  # fmt: skip


def test_phrase_table_covers_probe_tags():
    assert set(TAGS) <= set(PHRASES)
    assert PHRASES["arithmetic"] == "numbers and arithmetic"


def test_auto_name_single_tag():
    lift = {"arithmetic": 1.2, "code": 0.7, "science": -0.1}
    assert auto_name(lift, ["7", "plus"]) == "numbers and arithmetic"


def test_auto_name_single_tag_when_second_is_negative():
    assert auto_name({"code": 0.5, "science": -0.3}, []) == PHRASES["code"]


def test_auto_name_two_tags():
    lift = {"french": 0.9, "spanish": 0.8, "code": 0.1}
    assert auto_name(lift, ["le"]) == f"{PHRASES['french']} + {PHRASES['spanish']}"


def test_auto_name_tokens():
    lift = {"french": 0.4, "spanish": 0.3}
    assert auto_name(lift, ["le", "la", "de", "et"]) == "tokens: 'le', 'la', 'de'"
    assert auto_name({}, ["x"]) == "tokens: 'x'"


def test_auto_name_top_below_threshold_but_two_close():
    # top 0.6 is not 1.5x the second 0.55, and both are >= 0.5: joined
    assert auto_name({"science": 0.6, "code": 0.55}, []) == (
        f"{PHRASES['science']} + {PHRASES['code']}"
    )
    # top 0.6 is not 1.5x 0.45, and the second is < 0.5: tokens
    assert auto_name({"science": 0.6, "code": 0.45}, ["a"]) == "tokens: 'a'"


def test_auto_name_quiet_and_unknown_tag():
    assert auto_name({"code": 3.0}, ["x"], quiet=True) == "Quiet"
    assert auto_name({"my-tag": 2.0}, []) == "my-tag"
    assert auto_name({}, []) == "no clear pattern"


def test_fires_most_on():
    lift = {"a": 0.9, "b": 0.5, "c": 0.7, "d": 0.6, "e": 0.2}
    assert fires_most_on(lift, ["x"]) == ["a", "c", "d"]
    assert fires_most_on({"a": 0.4}, ["x", "y", "z", "w"]) == ["'x'", "'y'", "'z'"]
    assert fires_most_on({"a": 0.5}, []) == ["a"]


# ---- part statistics -------------------------------------------------------


def make_case():
    probes = [
        Probe("p-0", ("code",), "zero"),
        Probe("p-1", ("code", "science"), "one"),
        Probe("p-2", ("science",), "two"),
        Probe("p-3", ("emotion",), "three"),
    ]
    # 5 neurons over 2 layers [3, 2]; parts: 0 = {0, 1, 3}, 1 = {2}, quiet 2 = {4}
    Z = np.array(
        [
            [2.0, 1.0, -1.0, -2.0],
            [1.0, 2.0, -2.0, -1.0],
            [-1.0, -1.0, 1.0, 1.0],
            [1.5, 1.5, -1.5, -1.5],
            [0.0, 0.0, 0.0, 0.0],
        ],
        np.float32,
    )
    part = np.array([0, 0, 1, 0, 2], np.uint8)
    n = 5
    tp = TopPairs(
        np.full((n, TOP_N), -1, np.int32),
        np.full((n, TOP_N), -1, np.int32),
        np.zeros((n, TOP_N), np.float32),
    )
    tokens = [["<bos>", "▁foo", "▁bar"], ["<bos>", "▁foo", "baz"], ["<bos>", "x"], ["<bos>", "y"]]
    # neuron 0: foo (p0), foo (p1), bar (p0); neuron 1: foo (p1), baz (p1); neuron 3: bar (p0)
    for nrn, pairs in {0: [(0, 1), (1, 1), (0, 2)], 1: [(1, 1), (1, 2)], 3: [(0, 2)]}.items():
        for s, (pr, t) in enumerate(pairs):
            tp.probe[nrn, s], tp.token[nrn, s], tp.value[nrn, s] = pr, t, 1.0 - s * 0.1
    tp.probe[2, 0], tp.token[2, 0] = 2, 1
    return probes, Z, part, tp, tokens


def test_part_stats():
    probes, Z, part, tp, tokens = make_case()
    stats = part_stats(part, 3, Z, [3, 2], probes, tp, tokens)
    assert [s["id"] for s in stats] == [0, 1, 2]
    s0 = stats[0]
    assert s0["size"] == 3
    assert s0["blocks"] == [2, 1]
    resp = Z[[0, 1, 3]].mean(0)  # [1.5, 1.5, -1.5, -1.5]
    assert [p["id"] for p in s0["top_prompts"]] == ["p-0", "p-1", "p-2", "p-3"]  # ties: probe order
    assert s0["top_prompts"][0] == {"id": "p-0", "prompt": "zero", "score": pytest.approx(1.5)}
    overall = resp.mean()
    assert s0["tag_lift"]["code"] == pytest.approx(resp[[0, 1]].mean() - overall)
    assert s0["tag_lift"]["science"] == pytest.approx(resp[[1, 2]].mean() - overall)
    assert s0["tag_lift"]["emotion"] == pytest.approx(resp[3] - overall)
    assert list(s0["tag_lift"]) == sorted(s0["tag_lift"])
    # foo x3 survives ("▁" stripped); bar x2 and baz x1 are below the count floor of 3
    assert s0["top_tokens"] == ["foo"]
    assert stats[1]["top_tokens"] == []
    assert stats[2]["size"] == 1 and stats[2]["blocks"] == [0, 1]
    assert stats[2]["top_tokens"] == []
    assert stats[2]["top_prompts"] == []  # an all-zero response names no prompts


def test_part_stats_limits_and_empty_part():
    _, Z, part, tp, tokens = make_case()
    many = [Probe(f"q-{i}", ("code",), f"prompt {i}") for i in range(12)]
    Z12 = np.tile(Z, (1, 3))
    stats = part_stats(part, 4, Z12, [3, 2], many, tp, tokens + tokens + tokens)
    assert len(stats[0]["top_prompts"]) == 8
    assert stats[3]["size"] == 0
    assert stats[3]["top_prompts"] == [] and stats[3]["top_tokens"] == []
    assert all(np.isfinite(v) for s in stats for v in s["tag_lift"].values())


def test_top_tokens_ranked_by_lift_not_frequency():
    """'the' is frequent in every part; a token specific to part 0 must outrank it."""
    probes = [Probe("p-0", ("code",), "x")]
    tokens = [["the", "glyph", "pad"]]
    n = 6
    part = np.array([0, 0, 1, 1, 2, 2], np.uint8)
    tp = TopPairs(
        np.full((n, TOP_N), -1, np.int32),
        np.full((n, TOP_N), -1, np.int32),
        np.zeros((n, TOP_N), np.float32),
    )
    # every neuron: "the" x5; part 0 neurons also "glyph" x2 each (4 in the part)
    for nrn in range(n):
        slots = [0] * 5 + ([1, 1] if nrn < 2 else [2])
        for s, t in enumerate(slots):
            tp.probe[nrn, s], tp.token[nrn, s] = 0, t
    Z = np.zeros((n, 1), np.float32)
    stats = part_stats(part, 3, Z, [6], probes, tp, tokens)
    assert stats[0]["top_tokens"] == ["glyph", "the"]  # glyph count 4 >= 3, lift 3.0 > 0.85
    assert stats[1]["top_tokens"] == ["the"]  # "pad" x2 is below the floor


def test_long_tokens_and_names_truncated():
    probes = [Probe("p-0", ("code",), "x")]
    long = "w" * 500
    tokens = [[long]]
    tp = TopPairs(np.zeros((1, TOP_N), np.int32), np.zeros((1, TOP_N), np.int32),
                  np.ones((1, TOP_N), np.float32))  # fmt: skip
    stats = part_stats(np.zeros(1, np.uint8), 1, np.zeros((1, 1), np.float32), [1], probes, tp,
                       tokens)  # fmt: skip
    assert stats[0]["top_tokens"] == ["w" * 200]
    assert len(auto_name({}, stats[0]["top_tokens"])) <= 200
    assert len(auto_name({"t" * 300: 2.0}, [])) <= 200


def test_quiet_fires_on_nothing():
    assert fires_most_on({"code": 3.0}, ["x"], quiet=True) == []
