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


@pytest.mark.parametrize("num_layers", [100_000_000, 1, 4097])
def test_num_layers_must_match_components(valid, tmp_path, num_layers):
    with zipfile.ZipFile(valid) as z:
        m = edit_json(
            z.read("manifest.json"), lambda o: o["model"].update(num_layers=num_layers)
        )
    _has(_problems(valid, tmp_path, replace={"manifest.json": m}), "num_layers")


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


def _edit(valid, tmp_path, name, fn, **kw):
    with zipfile.ZipFile(valid) as z:
        data = edit_json(z.read(name), fn)
    return _problems(valid, tmp_path, replace={name: data, **kw.pop("replace", {})}, **kw)


def test_chunk_width_must_match_model(valid, tmp_path):
    def widen(o):
        o["components"][0]["width"] += 1

    _has(_edit(valid, tmp_path, "model.json", widen), "width")


def test_chunk_dtype_must_match_manifest(valid, tmp_path):
    def f32(o):
        o["capture"]["storage_dtype"] = "float32"

    _has(_edit(valid, tmp_path, "manifest.json", f32), "storage_dtype")


def test_chunk_referenced_twice(valid, tmp_path):
    first, second = _chunk_names(valid)[:2]

    def alias(o):
        for c in o["chunks"]:
            if c["entry"] == second:
                c["entry"] = first

    problems = _edit(valid, tmp_path, "tensors/index.json", alias, drop=[second])
    _has(problems, "more than once")
    _has(problems, "does not match")


def test_chunk_path_must_match_layer(valid, tmp_path):
    first = _chunk_names(valid)[0]
    moved = first.replace("layer_000", "layer_007")
    with zipfile.ZipFile(valid) as z:
        data = z.read(first)

    def rename(o):
        for c in o["chunks"]:
            if c["entry"] == first:
                c["entry"] = moved

    problems = _edit(
        valid, tmp_path, "tensors/index.json", rename, drop=[first], add=[(moved, data)]
    )
    _has(problems, "does not match")


def _stats_edit(fn):
    def edit(o):
        fn(o["kinds"]["mlp.intermediate"])

    return edit


def test_stats_needs_one_layer_per_model_layer(valid, tmp_path):
    def keep_one(k):
        k["layers"] = k["layers"][:1]

    _has(_edit(valid, tmp_path, "stats.json", _stats_edit(keep_one)), "stats")

    def dup(k):
        k["layers"][1] = dict(k["layers"][0])

    _has(_edit(valid, tmp_path, "stats.json", _stats_edit(dup)), "stats")


def test_stats_token_rms_length(valid, tmp_path):
    def cut(k):
        k["layers"][0]["token_rms"] = k["layers"][0]["token_rms"][:1]

    _has(_edit(valid, tmp_path, "stats.json", _stats_edit(cut)), "token_rms")


def test_stats_max_location_in_range(valid, tmp_path):
    def far(k):
        k["layers"][0]["max"]["position"] = 99999

    _has(_edit(valid, tmp_path, "stats.json", _stats_edit(far)), "max.position")

    def wide(k):
        k["layers"][0]["max"]["unit"] = 99999

    _has(_edit(valid, tmp_path, "stats.json", _stats_edit(wide)), "max.unit")


def test_stats_excluded_and_levels(valid, tmp_path):
    def excl(k):
        k["excluded_positions"] = [99999]

    _has(_edit(valid, tmp_path, "stats.json", _stats_edit(excl)), "excluded_positions")

    def levels(o):
        o["pct_levels"][0] = 2

    _has(_edit(valid, tmp_path, "stats.json", levels), "pct_levels")


def test_event_positions_in_token_range(valid, tmp_path):
    def far(o):
        o[0]["query_positions"] = [5000]

    _has(_edit(valid, tmp_path, "events.json", far), "query_positions")

    def predicted(o):
        o[-1]["predicted_position"] = 5000

    _has(_edit(valid, tmp_path, "events.json", predicted), "predicted_position")

    def emitted(o):
        o[0]["emitted_token_id"] = 10**12

    _has(_edit(valid, tmp_path, "events.json", emitted), "emitted_token_id")


def test_unknown_extra_entry(valid, tmp_path):
    _has(_problems(valid, tmp_path, add=[("index.html", b"<html>")]), "unexpected entry")
    stray = "tensors/mlp/layer_000/chunk_099.safetensors"
    _has(_problems(valid, tmp_path, add=[(stray, b"x")]), "unexpected entry")


def test_inspect_handles_null_layer_max(valid, tmp_path, capsys):
    def null_max(k):
        k["layers"][0]["max"] = {"value": None, "position": None, "unit": None}

    with zipfile.ZipFile(valid) as z:
        data = edit_json(z.read("stats.json"), _stats_edit(null_max))
    bad = rewrite_archive(valid, tmp_path / "n.natlas", replace={"stats.json": data})
    assert cli.main(["inspect", str(bad)]) == 0
    assert "max=None" in capsys.readouterr().out


@pytest.mark.parametrize("keep", [0.25, 0.5, 0.9, 0.999])
def test_truncated_zip_returns_messages(valid, tmp_path, keep):
    data = valid.read_bytes()
    p = tmp_path / "cut.natlas"
    p.write_bytes(data[: int(len(data) * keep)])
    problems = validate_natlas(p)
    assert problems and all(isinstance(m, str) for m in problems)


def test_safetensors_header_longer_than_entry(valid, tmp_path):
    name = _chunk_names(valid)[0]
    short = (4096).to_bytes(8, "little") + b'{"values":{}}'  # under the 1 MiB bound, past the end
    _has(_problems(valid, tmp_path, replace={name: short}), "header length 4096")
