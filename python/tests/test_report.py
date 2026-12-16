import json

import numpy as np
import pytest
import torch

from neural_atlas.adapters.gated_mlp import GatedMLPAdapter
from neural_atlas.analysis import report
from neural_atlas.capture.generate import run_capture
from neural_atlas.capture.raw_writer import write_raw_capture

from .conftest import PROMPT


@pytest.fixture(scope="module")
def captures(tiny_gemma, tmp_path_factory):
    root = tmp_path_factory.mktemp("suite")
    points = GatedMLPAdapter().capture_points(tiny_gemma)
    for name, n in (("alpha", 3), ("beta", 6)):
        result = run_capture(
            tiny_gemma, PROMPT, points, max_new_tokens=n, storage_dtype=torch.float16
        )
        write_raw_capture(result, root / name, {"model": {"checkpoint": "tiny"}})
    return root, [report.load_capture(root / n) for n in ("alpha", "beta")]


def test_load_capture_shapes_and_pieces(captures):
    _, caps = captures
    for c in caps:
        n_layers, t, _ = c.acts.shape
        assert c.acts.dtype == np.float32
        assert n_layers == 3
        assert len(c.pieces) == t


def test_find_capture_dirs_accepts_single_and_suite(captures):
    root, _ = captures
    assert [p.name for p in report.find_capture_dirs(root)] == ["alpha", "beta"]
    assert [p.name for p in report.find_capture_dirs(root / "beta")] == ["beta"]


def test_make_figures_writes_expected_files(captures, tmp_path):
    _, caps = captures
    paths = report.make_figures(caps, tmp_path / "out")
    names = sorted(p.name for p in paths)
    assert names == sorted(
        [
            "overview-alpha.png",
            "overview-beta.png",
            "layer-rms-by-depth.png",
            "histograms.png",
            "transforms-alpha.png",
            "summary.json",
        ]
    )
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == names
    for p in paths:
        if p.suffix == ".png":
            assert p.stat().st_size < 400_000


def test_summary_is_strict_json_with_matching_shapes(captures, tmp_path):
    _, caps = captures
    paths = report.make_figures(caps, tmp_path)
    summary = json.loads(next(p for p in paths if p.name == "summary.json").read_text())
    for c in caps:
        s = summary["captures"][c.name]
        t = c.acts.shape[1]
        assert np.array(s["token_rms"]).shape == (3, t)
        assert np.array(s["layer_percentiles"]).shape == (3, 9)
        assert len(s["near_zero_fraction"]) == 3
        assert len(s["top_rms_tokens"]) == 5
        assert set(s["top_rms_tokens"][0]) == {"position", "piece", "mean_rms"}
    assert len(summary["layer_median_rms"]) == 3
    assert len(summary["top20_jaccard"]) == 3
    assert all(0 <= j <= 1 for j in summary["top20_jaccard"])


def test_nonfinite_becomes_null(captures):
    _, caps = captures
    bad = report.Capture(caps[0].name, caps[0].acts.copy(), caps[0].pieces, caps[0].manifest)
    bad.acts[0, 0, 0] = np.nan
    summary = report.summarize([bad, caps[1]])
    text = report.dumps_strict(summary)
    assert "NaN" not in text
    assert json.loads(text)["captures"][bad.name]["token_rms"][0][0] is None


def test_pieces_display_replaces_sentencepiece_marker():
    assert report.display_piece("▁is") == "␣is"
