import hashlib
import json
import os
import stat
import zipfile

import pytest
import torch
from jsonschema import Draft202012Validator

from neural_atlas import cli
from neural_atlas.adapters.gated_mlp import GatedMLPAdapter
from neural_atlas.capture.generate import run_capture
from neural_atlas.natlas import writer
from neural_atlas.natlas.chunks import ChunkSink, read_layer
from neural_atlas.natlas.reader import open_natlas
from neural_atlas.natlas.writer import load_schema, write_natlas
from tests.conftest import PROMPT
from tests.test_suite import FakeTokenizer

METADATA = {
    "provenance": "synthetic",
    "model": {
        "architecture": "gemma3_text",
        "family": "gemma",
        "checkpoint": "tiny",
        "revision": None,
        "num_layers": 3,
        "hidden_size": 32,
        "intermediate_size": 48,
        "vocab_size": 97,
    },
    "runtime": {
        "name": "pytorch",
        "torch_version": "x",
        "transformers_version": "y",
        "python": "3.12",
        "device": "cpu",
        "compute_dtype": "float32",
        "attention_backend": "eager",
    },
    "capture": {"max_new_tokens": 4, "chat_template": False},
    "text": {"prompt": "p", "answer": "a"},
}


def _capture(model, tmp_path, max_new_tokens=4):
    points = GatedMLPAdapter().capture_points(model)
    sink = ChunkSink(tmp_path / "chunks", {p.layer: p.width for p in points}, torch.float16)
    return run_capture(model, PROMPT, points, max_new_tokens=max_new_tokens, sink=sink)


def test_write_and_read_round_trip(tiny_gemma, tmp_path):
    result = _capture(tiny_gemma, tmp_path)
    out = write_natlas(result, tmp_path / "a.natlas", METADATA)
    assert out == tmp_path / "a.natlas"

    with zipfile.ZipFile(out) as z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        assert all(i.compress_type == zipfile.ZIP_STORED for i in infos)
        assert all(i.date_time == (1980, 1, 1, 0, 0, 0) for i in infos)
        expected = [
            "manifest.json",
            "model.json",
            "tokens.json",
            "events.json",
            "tensors/index.json",
            *[c.entry for c in sorted(result.chunks, key=lambda c: (c.layer, c.position_start))],
            "stats.json",
            "checksums.json",
        ]
        assert names == expected
        sums = json.loads(z.read("checksums.json"))
        assert sums["algorithm"] == "sha256"
        assert set(sums["entries"]) == set(names) - {"checksums.json"}
        for name, digest in sums["entries"].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
        schemas = {
            "manifest.json": "manifest",
            "model.json": "model",
            "tokens.json": "tokens",
            "events.json": "events",
            "tensors/index.json": "tensor-index",
            "stats.json": "stats",
            "checksums.json": "checksums",
        }
        for entry, schema in schemas.items():
            Draft202012Validator(load_schema(schema)).validate(json.loads(z.read(entry)))

    arc = open_natlas(out)
    assert arc.manifest["format"] == "natlas"
    assert arc.manifest["status"] == "complete"
    assert arc.manifest["capture"]["stop_reason"] == result.stop_reason
    assert arc.manifest["capture"]["storage_dtype"] == "float16"
    assert len(arc.tokens) == len(result.tokens)
    assert len(arc.events) == len(result.events)
    assert [c["layer"] for c in arc.model["components"]] == [0, 1, 2]
    assert "mlp.intermediate" in arc.stats["kinds"]
    for layer in range(3):
        assert torch.equal(arc.layer(layer), read_layer(result.chunks, layer))


def test_overrides_make_archive_reproducible(tiny_gemma, tmp_path):
    a = write_natlas(
        _capture(tiny_gemma, tmp_path / "x"),
        tmp_path / "a.natlas",
        METADATA,
        trace_id="00000000-0000-4000-8000-000000000000",
        created_at="2026-01-01T00:00:00Z",
    )
    b = write_natlas(
        _capture(tiny_gemma, tmp_path / "y"),
        tmp_path / "b.natlas",
        METADATA,
        trace_id="00000000-0000-4000-8000-000000000000",
        created_at="2026-01-01T00:00:00Z",
    )
    assert a.read_bytes() == b.read_bytes()


def test_failure_leaves_nothing(tiny_gemma, tmp_path, monkeypatch):
    result = _capture(tiny_gemma, tmp_path / "work")
    dest = tmp_path / "dest"
    dest.mkdir()

    def boom(zf, *a, **k):
        zf.writestr("manifest.json", b"{}")
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(writer, "_pack_entries", boom)
    with pytest.raises(RuntimeError, match="disk on fire"):
        write_natlas(result, dest / "a.natlas", METADATA)
    assert list(dest.iterdir()) == []


def test_refuses_existing_destination(tiny_gemma, tmp_path):
    result = _capture(tiny_gemma, tmp_path / "work")
    dest = tmp_path / "a.natlas"
    dest.write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        write_natlas(result, dest, METADATA)
    assert dest.read_bytes() == b"keep me"


def test_missing_schema_folder_fails_clearly(monkeypatch, tmp_path):
    monkeypatch.setattr(writer, "SCHEMA_DIR", tmp_path / "nope")
    with pytest.raises(FileNotFoundError, match="trace-schema"):
        load_schema("manifest")


def _capture_kwargs():
    return {
        "max_new_tokens": 3,
        "max_prompt_tokens": 256,
        "storage": "float16",
        "raw": False,
        "model_id": "tiny",
        "revision": None,
        "dtype": "float32",
    }


def test_capture_prompt_writes_valid_natlas(tiny_gemma, tmp_path):
    out = tmp_path / "o.natlas"
    summary = cli.capture_prompt(
        tiny_gemma, FakeTokenizer(), "one two three", out=out, **_capture_kwargs()
    )
    assert summary is not None and summary.out == out
    arc = open_natlas(out)
    assert arc.manifest["provenance"] == "recorded"
    assert arc.manifest["text"]["prompt"] == "one two three"
    assert [p.name for p in tmp_path.iterdir()] == ["o.natlas"]


def test_forward_failure_mid_capture_leaves_nothing(tiny_gemma, tmp_path, monkeypatch):
    calls = {"n": 0}
    original = type(tiny_gemma).forward

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("forward exploded")
        return original(self, *a, **k)

    monkeypatch.setattr(type(tiny_gemma), "forward", flaky)
    with pytest.raises(RuntimeError, match="forward exploded"):
        cli.capture_prompt(
            tiny_gemma,
            FakeTokenizer(),
            "one two three",
            out=tmp_path / "o.natlas",
            **_capture_kwargs(),
        )
    assert list(tmp_path.iterdir()) == []


def test_capture_out_must_end_in_natlas(no_model_cli, tmp_path, capsys):
    code = cli.main(["capture", "--model", "m", "--prompt", "p", "--out", str(tmp_path / "o")])
    assert code == 2
    assert ".natlas" in capsys.readouterr().err


@pytest.fixture
def no_model_cli(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("model must not be loaded")

    monkeypatch.setattr(cli, "load_model", boom)


def test_invalid_archive_is_not_published(tiny_gemma, tmp_path, monkeypatch):
    result = _capture(tiny_gemma, tmp_path / "work")
    dest = tmp_path / "dest"
    dest.mkdir()
    real = writer.build_stats

    def drop_a_layer(chunks, tokens):
        stats = real(chunks, tokens)
        stats["kinds"]["mlp.intermediate"]["layers"].pop()
        return stats

    monkeypatch.setattr(writer, "build_stats", drop_a_layer)
    with pytest.raises(writer.NatlasValidationError, match="stats") as info:
        write_natlas(result, dest / "a.natlas", METADATA)
    assert info.value.problems
    assert list(dest.iterdir()) == []


def test_published_archive_respects_umask(tiny_gemma, tmp_path):
    old = os.umask(0o022)
    try:
        out = write_natlas(_capture(tiny_gemma, tmp_path / "w"), tmp_path / "a.natlas", METADATA)
    finally:
        os.umask(old)
    assert stat.S_IMODE(out.stat().st_mode) == 0o644


def test_temp_names_are_recognisable(tiny_gemma, tmp_path, monkeypatch):
    seen = []

    def spy(zf, *a, **k):
        seen.extend(p.name for p in tmp_path.iterdir())
        raise RuntimeError("stop")

    monkeypatch.setattr(writer, "_pack_entries", spy)
    with pytest.raises(RuntimeError):
        write_natlas(_capture(tiny_gemma, tmp_path / "w"), tmp_path / "a.natlas", METADATA)
    assert any(n.startswith(".natlas-tmp-a.natlas.") for n in seen), seen


def test_capture_removes_stale_temps_for_same_destination(tiny_gemma, tmp_path):
    stale_file = tmp_path / ".natlas-tmp-o.natlas.abc123.tmp"
    stale_file.write_bytes(b"left by a hard kill")
    stale_dir = tmp_path / ".natlas-tmp-o.natlas.chunks.xyz"
    (stale_dir / "tensors").mkdir(parents=True)
    other = tmp_path / ".natlas-tmp-other.natlas.abc.tmp"
    other.write_bytes(b"someone else's")
    out = tmp_path / "o.natlas"
    cli.capture_prompt(tiny_gemma, FakeTokenizer(), "one two", out=out, **_capture_kwargs())
    assert sorted(p.name for p in tmp_path.iterdir()) == [other.name, "o.natlas"]
