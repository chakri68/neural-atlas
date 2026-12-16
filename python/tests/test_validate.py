import time
import zipfile

import pytest
import torch

from neural_atlas import cli
from neural_atlas.adapters.gated_mlp import GatedMLPAdapter
from neural_atlas.capture.generate import run_capture
from neural_atlas.natlas.chunks import ChunkSink
from neural_atlas.natlas.testing import edit_json, edit_safetensors_header, rewrite_archive
from neural_atlas.natlas.validate import validate_natlas
from neural_atlas.natlas.writer import write_natlas
from tests.conftest import PROMPT
from tests.test_natlas_writer import METADATA


@pytest.fixture(scope="module")
def valid(tiny_gemma, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("valid")
    points = GatedMLPAdapter().capture_points(tiny_gemma)
    sink = ChunkSink(tmp / "chunks", {p.layer: p.width for p in points}, torch.float16)
    result = run_capture(tiny_gemma, PROMPT, points, max_new_tokens=4, sink=sink)
    return write_natlas(result, tmp / "ok.natlas", METADATA)


def _chunk_names(path):
    with zipfile.ZipFile(path) as z:
        return [n for n in z.namelist() if n.endswith(".safetensors")]


def _problems(valid, tmp_path, **kw):
    return validate_natlas(rewrite_archive(valid, tmp_path / "bad.natlas", **kw))


def _has(problems, text):
    assert any(text in p for p in problems), problems


def test_valid_archive(valid):
    assert validate_natlas(valid) == []


def test_flipped_byte(valid, tmp_path):
    name = _chunk_names(valid)[0]
    with zipfile.ZipFile(valid) as z:
        data = bytearray(z.read(name))
    data[-1] ^= 0xFF
    _has(
        _problems(valid, tmp_path, replace={name: bytes(data)}, recompute_checksums=False),
        "checksum",
    )


def test_bad_path(valid, tmp_path):
    _has(_problems(valid, tmp_path, add=[("../evil", b"x")]), "path")
    _has(_problems(valid, tmp_path, add=[("/abs", b"x")]), "path")
    _has(_problems(valid, tmp_path, add=[("a\\b", b"x")]), "path")


def test_duplicate(valid, tmp_path):
    _has(_problems(valid, tmp_path, add=[("stats.json", b"{}")]), "duplicate")


def test_deflate(valid, tmp_path):
    _has(_problems(valid, tmp_path, compress=["tokens.json"]), "compression")


def test_schema_version(valid, tmp_path):
    with zipfile.ZipFile(valid) as z:
        m = edit_json(z.read("manifest.json"), lambda o: o.update(schema_version="2.0.0"))
    _has(_problems(valid, tmp_path, replace={"manifest.json": m}), "schema_version")


def test_header_shape(valid, tmp_path):
    name = _chunk_names(valid)[0]
    with zipfile.ZipFile(valid) as z:
        data = z.read(name)

    def bump(h):
        h["values"]["shape"][1] += 1

    _has(
        _problems(valid, tmp_path, replace={name: edit_safetensors_header(data, bump)}),
        "shape",
    )


def test_garbage_header_does_not_crash(valid, tmp_path):
    name = _chunk_names(valid)[0]
    huge = (2**60).to_bytes(8, "little") + b"junk"
    _has(_problems(valid, tmp_path, replace={name: huge}), "header")
    _has(_problems(valid, tmp_path, replace={name: b"abc"}), "header")


def test_missing_chunk(valid, tmp_path):
    name = _chunk_names(valid)[0]
    with zipfile.ZipFile(valid) as z:

        def cut(o):
            o["chunks"] = [c for c in o["chunks"] if c["entry"] != name]

        idx = edit_json(z.read("tensors/index.json"), cut)
    _has(_problems(valid, tmp_path, drop=[name], replace={"tensors/index.json": idx}), "coverage")


def test_token_order(valid, tmp_path):
    with zipfile.ZipFile(valid) as z:
        toks = edit_json(z.read("tokens.json"), lambda o: o[0].update(recorded=False))
    _has(_problems(valid, tmp_path, replace={"tokens.json": toks}), "unrecorded")


def test_not_a_zip(tmp_path):
    p = tmp_path / "x.natlas"
    p.write_bytes(b"not a zip")
    _has(validate_natlas(p), "zip")
    _has(validate_natlas(tmp_path / "missing.natlas"), "read")


def test_cli_validate_and_inspect(valid, tmp_path, capsys):
    assert cli.main(["validate", str(valid)]) == 0
    assert cli.main(["inspect", str(valid)]) == 0
    assert "tiny" in capsys.readouterr().out
    bad = rewrite_archive(valid, tmp_path / "bad.natlas", add=[("../evil", b"x")])
    assert cli.main(["validate", str(bad)]) == 1
    assert "path" in capsys.readouterr().out


def test_many_schema_errors_are_bounded(valid, tmp_path):
    # ~1 MiB of empty objects: each one breaks six "required" rules. Collecting every error
    # used to take tens of seconds and gigabytes; only the first few may be built.
    junk = b"[" + b",".join([b"{}"] * 350_000) + b"]"
    assert 1_000_000 < len(junk) < 1_100_000
    t0 = time.perf_counter()
    problems = _problems(valid, tmp_path, replace={"tokens.json": junk})
    assert time.perf_counter() - t0 < 2.0
    _has(problems, "schema: tokens.json")
    assert sum(p.startswith("schema: tokens.json") for p in problems) <= 5


def test_schema_caps_lengths(valid, tmp_path):
    with zipfile.ZipFile(valid) as z:
        m = edit_json(z.read("manifest.json"), lambda o: o["model"].update(family="x" * 5000))
    _has(_problems(valid, tmp_path, replace={"manifest.json": m}), "schema: manifest.json")
