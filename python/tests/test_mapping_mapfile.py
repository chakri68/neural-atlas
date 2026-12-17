import base64
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from neural_atlas.cli import main
from neural_atlas.mapping.mapfile import (
    MapData,
    MapError,
    model_slug,
    parse_map,
    read_map,
    set_names,
    write_map,
)
from neural_atlas.natlas.testing import save_tiny_model
from neural_atlas.natlas.writer import load_schema

SUBSET = Path(__file__).resolve().parent / "fixtures" / "mapping-30.json"


def part_entry(i, size, blocks, auto="tokens: 'a'"):
    return {
        "id": i,
        "auto_name": auto,
        "name": None,
        "reviewed": False,
        "size": size,
        "blocks": blocks,
        "tag_lift": {"code": 0.75, "science": -0.25},
        "top_prompts": [{"id": "p-1", "prompt": "hello", "score": 1.5}],
        "top_tokens": ["a", "b"],
    }


def sample(**over):
    part = np.array([0, 1, 0, 1, 2], np.uint8)
    data = MapData(
        model={"id": "tiny", "revision": None, "kind": "mlp", "widths": [3, None, 2]},
        probe_set={"id": "mapping-30", "sha256": "0" * 64, "count": 30},
        settings={"k": 2, "seed": 0, "ari": 0.8125, "topk": 3},
        parts=[
            part_entry(0, 2, [2, 0, 0], "numbers and arithmetic"),
            part_entry(1, 2, [1, 0, 1]),
            part_entry(2, 1, [0, 0, 1], "Quiet"),
        ],
        part=part,
        uv=np.array([[0.5, -0.5], [1, -1], [0.1, 0.2], [-0.3, 0], [0, 0]], np.float32),
        confidence=np.array([1.0, 0.5, 0.75, 0.6, 1.0], np.float32),
    )
    return dataclasses.replace(data, **over)


def doc_of(path):
    return json.loads(Path(path).read_text())


def put(path, doc):
    Path(path).write_text(json.dumps(doc))


def test_round_trip_and_schema(tmp_path):
    path = tmp_path / "x.map.json"
    data = sample()
    write_map(path, data)
    doc = doc_of(path)
    Draft202012Validator(load_schema("natlas-map")).validate(doc)
    assert doc["format"] == "natlas-map" and doc["version"] == 1
    assert list(doc) == [
        "format", "version", "model", "probe_set", "settings", "parts", "neurons",
    ]  # fmt: skip
    n = 5
    assert len(base64.b64decode(doc["neurons"]["part"])) == n
    assert len(base64.b64decode(doc["neurons"]["uv"])) == 4 * n
    assert len(base64.b64decode(doc["neurons"]["confidence"])) == n
    back = read_map(path)
    assert back.model == data.model and back.parts == data.parts
    assert back.settings == data.settings and back.probe_set == data.probe_set
    assert np.array_equal(back.part, data.part)
    np.testing.assert_allclose(back.uv, data.uv, atol=1 / 32767)
    np.testing.assert_allclose(back.confidence, data.confidence, atol=1 / 255)
    assert back.uv.dtype == np.float32 and back.confidence.dtype == np.float32
    raw = np.frombuffer(base64.b64decode(doc["neurons"]["uv"]), "<i2")
    assert raw[:4].tolist() == [16384, -16384, 32767, -32767]
    # writing what was read gives the same bytes
    again = tmp_path / "y.map.json"
    write_map(again, back)
    assert again.read_bytes() == path.read_bytes()


@pytest.mark.parametrize(
    "bad",
    [
        {"uv": np.full((5, 2), np.nan, np.float32)},
        {"part": np.array([0, 1, 0, 1, 3], np.uint8)},
        {"part": np.array([0, 1, 0, 1], np.uint8)},
        {"confidence": np.array([1, 1, 1, 1, 2], np.float32)},
    ],
)
def test_write_rejects_bad_data(tmp_path, bad):
    with pytest.raises(MapError):
        write_map(tmp_path / "x.map.json", sample(**bad))
    assert not list(tmp_path.iterdir())  # nothing half-written


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def hostile(tmp_path, edit):
    path = tmp_path / "x.map.json"
    write_map(path, sample())
    doc = doc_of(path)
    edit(doc)
    put(path, doc)
    return path


@pytest.mark.parametrize(
    ("name", "edit"),
    [
        ("long part", lambda d: d["neurons"].update(part=_b64(np.zeros(6, np.uint8)))),
        ("short part", lambda d: d["neurons"].update(part=_b64(np.zeros(4, np.uint8)))),
        ("long uv", lambda d: d["neurons"].update(uv=_b64(np.zeros(12, "<i2")))),
        ("short conf", lambda d: d["neurons"].update(confidence=_b64(np.zeros(3, np.uint8)))),
        (
            "part id >= parts",
            lambda d: d["neurons"].update(part=_b64(np.array([0, 1, 0, 3, 2], np.uint8))),
        ),
        ("uv -32768", lambda d: d["neurons"].update(uv=_b64(np.full(10, -32768, "<i2")))),
        ("bad base64", lambda d: d["neurons"].update(part="AAA*AAA=")),
        ("widths truncated", lambda d: d["model"].update(widths=[3, None])),
        ("widths edited", lambda d: d["model"].update(widths=[3, None, 9])),
        ("format", lambda d: d.update(format="natlas")),
        ("extra field", lambda d: d.update(extra=1)),
        ("ids out of order", lambda d: d["parts"][0].update(id=1)),
        ("k mismatch", lambda d: d["settings"].update(k=5)),
        ("size mismatch", lambda d: d["parts"][0].update(size=3)),
        ("blocks mismatch", lambda d: d["parts"][0].update(blocks=[1, 0, 1])),
        ("blocks length", lambda d: d["parts"][0].update(blocks=[2, 0])),
    ],
)
def test_read_rejects_hostile(tmp_path, name, edit):
    with pytest.raises(MapError):
        read_map(hostile(tmp_path, edit))


def test_read_rejects_nan_literal_and_garbage(tmp_path):
    path = tmp_path / "x.map.json"
    write_map(path, sample())
    text = path.read_text().replace('"ari":0.8125', '"ari":NaN')
    assert "NaN" in text
    with pytest.raises(MapError):
        parse_map(text.encode())
    with pytest.raises(MapError):
        parse_map(b"\xff not json")
    with pytest.raises(MapError):
        parse_map(b"[]")
    with pytest.raises(MapError):
        read_map(tmp_path / "missing.map.json")


def test_hostile_counts_rejected_before_decoding(tmp_path, monkeypatch):
    """A huge declared width is caught by the length check, never by allocating it."""
    from neural_atlas.mapping import mapfile

    path = hostile(tmp_path, lambda d: d["model"].update(widths=[1_000_000, 1_000_000]))
    calls = []
    monkeypatch.setattr(mapfile, "_decode", lambda *a: calls.append(a))
    with pytest.raises(MapError):
        read_map(path)
    assert not calls


def test_set_names(tmp_path):
    path = tmp_path / "x.map.json"
    write_map(path, sample())
    out = set_names(path, {1: "word pieces"}, approve_all=False)
    doc = doc_of(path)
    assert doc["parts"][1]["name"] == "word pieces" and doc["parts"][1]["reviewed"] is True
    assert doc["parts"][1]["auto_name"] == "tokens: 'a'"
    assert doc["parts"][0]["reviewed"] is False and doc["parts"][0]["name"] is None
    assert out.parts == read_map(path).parts
    set_names(path, {}, approve_all=True)
    doc = doc_of(path)
    assert all(p["reviewed"] for p in doc["parts"])
    # a reviewed part always has a name: approving keeps the auto name as the name
    assert doc["parts"][0]["name"] == "numbers and arithmetic"
    assert doc["parts"][0]["auto_name"] == "numbers and arithmetic"
    assert doc["parts"][1]["name"] == "word pieces"
    for bad in ({9: "x"}, {0: ""}, {0: "x" * 201}):
        with pytest.raises(MapError):
            set_names(path, bad, approve_all=False)


def test_model_slug():
    assert model_slug("google/gemma-3-1b-it") == "gemma-3-1b-it"
    assert model_slug("/home/me/models/My Model/") == "my-model"
    assert model_slug("///") == "model"


# ---- end to end on the tiny model ------------------------------------------


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return save_tiny_model(tmp_path_factory.mktemp("tiny"))


def run_map(tiny_dir, out, run_dir, *extra):
    return main(
        ["map", "--model", str(tiny_dir), "--probes", str(SUBSET), "--out", str(out),
         "--run-dir", str(run_dir), *extra]
    )  # fmt: skip


def test_cli_map_end_to_end(tiny_dir, tmp_path, capsys):
    out = tmp_path / "tiny.map.json"
    assert run_map(tiny_dir, out, tmp_path / "run") == 0
    printed = capsys.readouterr().out
    assert "probes 30/30" in printed and "clustering k=12" in printed and "naming" in printed
    doc = doc_of(out)
    Draft202012Validator(load_schema("natlas-map")).validate(doc)
    m = read_map(out)
    assert m.model == {"id": str(tiny_dir), "revision": None, "kind": "mlp", "widths": [48] * 3}
    assert m.probe_set["id"] == "mapping-30" and m.probe_set["count"] == 30
    assert m.settings["k"] == len(m.parts) - 1 and m.settings["topk"] == 3
    assert m.parts[-1]["auto_name"] == "Quiet"
    assert all(not p["reviewed"] and p["name"] is None for p in m.parts)
    assert len(m.part) == 144

    assert main(["map-names", str(out)]) == 0
    listing = capsys.readouterr().out
    for p in m.parts:
        assert f"part {p['id']}: auto: {p['auto_name']}" in listing
    assert "Fires most on:" in listing and "From 30 probe prompts" in listing

    assert main(["map-names", str(out), "--set", "0=first part", "--set", "1=second"]) == 0
    capsys.readouterr()
    m2 = read_map(out)
    assert m2.parts[0]["name"] == "first part" and m2.parts[0]["reviewed"]
    assert not m2.parts[2]["reviewed"]
    assert main(["map-names", str(out), "--approve-all"]) == 0
    listing = capsys.readouterr().out
    assert "part 0: first part" in listing
    assert f"part 2: {m.parts[2]['auto_name']}  [reviewed" in listing
    assert all(p["reviewed"] for p in read_map(out).parts)
    for bad in (["--set", "x=y"], ["--set", "0"], ["--set", "99=y"], ["--set", "\u00b2=y"]):
        assert main(["map-names", str(out), *bad]) == 2
    capsys.readouterr()
    assert main(["map-names", str(out), "--set", "\u00b2=y"]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_cli_map_deterministic_and_resumes(tiny_dir, tmp_path, capsys):
    a, b = tmp_path / "a.map.json", tmp_path / "b.map.json"
    assert run_map(tiny_dir, a, tmp_path / "run-a") == 0
    assert run_map(tiny_dir, b, tmp_path / "run-b") == 0
    assert a.read_bytes() == b.read_bytes()
    capsys.readouterr()
    c = tmp_path / "c.map.json"
    assert run_map(tiny_dir, c, tmp_path / "run-a") == 0  # profiles reused from the run dir
    assert capsys.readouterr().out.splitlines()[1] == "probes 30/30"
    assert c.read_bytes() == a.read_bytes()


def test_cli_map_k_list_and_defaults(tiny_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["map", "--model", str(tiny_dir), "--probes", str(SUBSET), "--k-list", "4,6"]) == 0
    out = tmp_path / f"{model_slug(str(tiny_dir))}.map.json"
    assert read_map(out).settings["k"] in (4, 6)
    assert (tmp_path / f"{model_slug(str(tiny_dir))}.map.run").is_dir()
    for bad in ("4,x", "1", "30", ""):
        with pytest.raises(SystemExit):
            main(["map", "--model", str(tiny_dir), "--k-list", bad])


def test_cli_clean_errors(tiny_dir, tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("[]")
    assert main(["map", "--model", str(tiny_dir), "--probes", str(bad),
                 "--out", str(tmp_path / "o.map.json")]) == 2  # fmt: skip
    assert "error:" in capsys.readouterr().err
    garbage = tmp_path / "g.map.json"
    garbage.write_text("{}")
    assert main(["map-names", str(garbage)]) == 2
    assert main(["map-names", str(tmp_path / "missing.map.json")]) == 2
    assert "error:" in capsys.readouterr().err
