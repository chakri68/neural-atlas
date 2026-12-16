import itertools

import pytest
import torch
from safetensors import safe_open

from neural_atlas.adapters.gated_mlp import GatedMLPAdapter
from neural_atlas.capture.generate import run_capture
from neural_atlas.natlas import chunks
from neural_atlas.natlas.chunks import ChunkSink, positions_per_chunk, read_layer

from .conftest import PROMPT

ADAPTER = GatedMLPAdapter()


def test_positions_per_chunk():
    assert positions_per_chunk(6912, 2) == 303
    assert positions_per_chunk(40, 2) == 52428
    assert positions_per_chunk(10**9, 2) == 1


def test_sink_splits_and_round_trips(tiny_gemma, tmp_path, monkeypatch):
    monkeypatch.setattr(chunks, "CHUNK_TARGET_BYTES", 64)
    points = ADAPTER.capture_points(tiny_gemma)
    widths = {p.layer: p.width for p in points}
    kw = {"max_new_tokens": 6, "storage_dtype": torch.float16}
    plain = run_capture(tiny_gemma, PROMPT, points, **kw)
    sink = ChunkSink(tmp_path, widths, torch.float16)
    res = run_capture(tiny_gemma, PROMPT, points, sink=sink, **kw)
    assert res.activations == {}
    assert res.chunks is not None
    n = len(plain.positions)
    assert res.positions == plain.positions
    for p in points:
        cs = [c for c in res.chunks if c.layer == p.layer]
        assert len(cs) > 1
        assert cs[0].position_start == 0 and cs[-1].position_end == n
        for a, b in itertools.pairwise(cs):
            assert a.position_end == b.position_start
        for i, c in enumerate(cs):
            assert c.entry == f"tensors/mlp/layer_{p.layer:03d}/chunk_{i:03d}.safetensors"
            assert c.path.exists()
            assert c.dtype == "float16"
            with safe_open(c.path, "pt") as f:
                assert f.metadata() == {
                    "kind": "mlp.intermediate",
                    "layer": str(p.layer),
                    "position_start": str(c.position_start),
                }
        assert torch.equal(read_layer(res.chunks, p.layer), plain.activations[p.layer])
    for layer, st in plain.layer_stats.items():
        assert res.layer_stats[layer] == st


def test_sink_rejects_gap(tmp_path):
    sink = ChunkSink(tmp_path, {0: 4}, torch.float16)
    sink.append(0, [0, 1], torch.zeros(2, 4))
    with pytest.raises(ValueError, match="contiguous"):
        sink.append(0, [3], torch.zeros(1, 4))


def test_sink_owns_appended_data(tmp_path):
    sink = ChunkSink(tmp_path, {0: 4}, torch.float32)
    vals = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    expected = vals.clone()
    sink.append(0, [0, 1], vals)
    vals.zero_()
    infos = sink.close()
    assert torch.equal(read_layer(infos, 0), expected)


def test_sink_carries_remainders_across_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(chunks, "CHUNK_TARGET_BYTES", 24)  # width 4 * 2 bytes -> 3 per chunk
    sink = ChunkSink(tmp_path, {0: 4}, torch.float16)
    full = torch.arange(32, dtype=torch.float16).reshape(8, 4)
    sink.append(0, [0, 1, 2, 3, 4], full[:5])
    for i in (5, 6, 7):
        sink.append(0, [i], full[i : i + 1])
    infos = sink.close()
    assert [(c.position_start, c.position_end) for c in infos] == [(0, 3), (3, 6), (6, 8)]
    assert torch.equal(read_layer(infos, 0), full)
