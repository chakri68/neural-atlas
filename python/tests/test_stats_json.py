import json

import numpy as np
import torch

from neural_atlas.analysis.stats import layer_stats, to_unit
from neural_atlas.capture.generate import TokenRecord
from neural_atlas.natlas.chunks import ChunkSink
from neural_atlas.natlas.stats_json import build_stats


def _tokens(roles):
    return [
        TokenRecord(
            position=i,
            token_id=i,
            piece=f"t{i}",
            phase="prompt",
            recorded=True,
            role=r,
        )
        for i, r in enumerate(roles)
    ]


def _chunks(tmp_path, per_layer):
    widths = {i: v.shape[1] for i, v in enumerate(per_layer)}
    sink = ChunkSink(tmp_path, widths, torch.float32)
    for i, v in enumerate(per_layer):
        sink.append(i, list(range(v.shape[0])), v)
    return sink.close()


def test_symlog_ceiling_is_p999():
    rng = np.random.default_rng(0)
    x = np.abs(rng.lognormal(size=(20, 500)))
    s = layer_stats(x)
    p999 = s["percentiles"][7]
    u = to_unit(np.array([p999, p999 * 2, x.max()]), "symlog", s)
    assert np.all(np.abs(u - 1.0) < 1e-6)
    assert to_unit(np.array([s["percentiles"][3]]), "symlog", s)[0] < 1.0


def test_build_stats_shape_and_content_split(tmp_path):
    rng = np.random.default_rng(1)
    layers = []
    for _ in range(2):
        v = rng.normal(size=(6, 32)).astype(np.float32)
        v[1, 5] = 50.0
        layers.append(torch.from_numpy(v))
    chunks = _chunks(tmp_path, layers)
    roles = ["special", "template", "content", "content", "generated", "generated"]
    out = build_stats(chunks, _tokens(roles))
    json.dumps(out, allow_nan=False)
    assert out["pct_levels"] == [1, 5, 25, 50, 75, 95, 99, 99.9, 100]
    kind = out["kinds"]["mlp.intermediate"]
    assert kind["excluded_positions"] == [0, 1]
    assert len(kind["layers"]) == 2
    for lay in kind["layers"]:
        assert lay["percentiles_all"][-1] == 50.0
        assert lay["percentiles_content"][-1] < 50.0
        assert lay["max"]["position"] in (0, 1)
        assert lay["max"]["value"] == 50.0
        assert lay["max"]["unit"] == 5  # unit (column) index of the max, not a colour value
        assert len(lay["token_rms"]) == 6
        assert lay["count_all"] == 6 * 32
        assert lay["count_content"] == 4 * 32
        assert set(lay["hist"]) == {"edges", "counts", "below"}
    assert len(kind["shared_content_percentiles"]) == 9


def test_no_content_positions_gives_null(tmp_path):
    chunks = _chunks(tmp_path, [torch.ones(2, 8)])
    out = build_stats(chunks, _tokens(["special", "template"]))
    kind = out["kinds"]["mlp.intermediate"]
    assert kind["layers"][0]["percentiles_content"] is None
    assert kind["layers"][0]["count_content"] == 0
    assert kind["shared_content_percentiles"] is None
    json.dumps(out, allow_nan=False)


def test_nonfinite_token_rms_is_null(tmp_path):
    v = torch.ones(3, 8)
    v[1, 2] = float("inf")
    chunks = _chunks(tmp_path, [v])
    out = build_stats(chunks, _tokens(["content"] * 3))
    lay = out["kinds"]["mlp.intermediate"]["layers"][0]
    assert lay["token_rms"][1] is None
    assert lay["token_rms"][0] is not None
    assert lay["nonfinite"] == 1
    assert lay["max"]["position"] != 1 or lay["max"]["value"] == 1.0
    json.dumps(out, allow_nan=False)
