import pytest
import torch

from neural_atlas.adapters.gated_mlp import GatedMLPAdapter
from neural_atlas.capture.generate import run_capture
from neural_atlas.capture.raw_writer import read_raw_capture, write_raw_capture

from .conftest import PROMPT


def _capture(model):
    points = GatedMLPAdapter().capture_points(model)
    return run_capture(model, PROMPT, points, max_new_tokens=4, storage_dtype=torch.float16)


def test_round_trip_preserves_values_tokens_and_events(tiny_gemma, tmp_path):
    result = _capture(tiny_gemma)
    out = write_raw_capture(result, tmp_path / "run", {"model": {"checkpoint": "tiny"}})
    back = read_raw_capture(out)
    assert back["manifest"]["status"] == "complete"
    assert back["manifest"]["storage_dtype"] == "float16"
    assert back["manifest"]["model"] == {"checkpoint": "tiny"}
    assert [t["token_id"] for t in back["tokens"]] == [t.token_id for t in result.tokens]
    assert back["tokens"][-1]["recorded"] is False
    assert len(back["events"]) == len(result.events)
    for layer, vals in result.activations.items():
        assert torch.equal(back["activations"][layer], vals)


def test_refuses_to_overwrite_and_leaves_no_temp_dirs(tiny_gemma, tmp_path):
    result = _capture(tiny_gemma)
    write_raw_capture(result, tmp_path / "run", {})
    with pytest.raises(FileExistsError):
        write_raw_capture(result, tmp_path / "run", {})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run"]
