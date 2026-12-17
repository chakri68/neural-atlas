from pathlib import Path

from neural_atlas.capture.model_io import load_model
from neural_atlas.mapping.mapfile import read_map
from neural_atlas.mapping.probes import load_probes
from neural_atlas.mapping.run import run_map
from neural_atlas.natlas.testing import save_tiny_model

PROBES = Path(__file__).resolve().parent / "fixtures" / "mapping-30.json"


def kwargs(tmp_path):
    return {
        "model_id": "tiny",
        "revision": None,
        "dtype": "float32",
        "probe_set_id": "mapping-30",
        "probe_sha256": "0" * 64,
        "run_dir": tmp_path / "run",
        "out": tmp_path / "tiny.map.json",
    }


def test_run_map_writes_the_map_and_reports_stages(tmp_path):
    model, tok = load_model(str(save_tiny_model(tmp_path / "m")), None, "float32")
    seen = []
    data = run_map(
        model,
        tok,
        load_probes(PROBES),
        on_progress=lambda d, t: seen.append(("probes", d, t)),
        on_stage=lambda s, k: seen.append((s, k)),
        **kwargs(tmp_path),
    )
    assert data is not None and read_map(tmp_path / "tiny.map.json").settings == data.settings
    assert seen[0] == ("probes", 0, 30) and ("probes", 30, 30) in seen
    assert seen[-1] == ("naming", None)


def test_run_map_cancel_returns_none_and_writes_nothing(tmp_path):
    model, tok = load_model(str(save_tiny_model(tmp_path / "m")), None, "float32")
    probes = load_probes(PROBES)
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 3

    assert run_map(model, tok, probes, should_stop=stop, **kwargs(tmp_path)) is None
    assert not (tmp_path / "tiny.map.json").exists()
    # cancel during clustering: every probe done, then stop
    assert run_map(model, tok, probes, **kwargs(tmp_path)) is not None
    (tmp_path / "tiny.map.json").unlink()
    assert run_map(model, tok, probes, should_stop=lambda: True, **kwargs(tmp_path)) is None
    assert not (tmp_path / "tiny.map.json").exists()
