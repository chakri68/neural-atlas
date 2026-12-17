import pytest

from neural_atlas import cli


@pytest.fixture
def no_model(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("model must not be loaded")

    monkeypatch.setattr(cli, "load_model", boom)


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--max-new-tokens", "129"),
        ("--max-new-tokens", "0"),
        ("--max-prompt-tokens", "257"),
        ("--max-prompt-tokens", "0"),
    ],
)
def test_capture_rejects_out_of_range_limits(no_model, tmp_path, flag, value):
    argv = [
        "capture",
        "--model",
        "m",
        "--prompt",
        "p",
        "--out",
        str(tmp_path / "o.natlas"),
        flag,
        value,
    ]
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2


@pytest.mark.parametrize(
    "flag,value", [("--max-new-tokens", "129"), ("--max-prompt-tokens", "257")]
)
def test_suite_rejects_out_of_range_limits(no_model, tmp_path, flag, value):
    argv = [
        "capture-suite",
        "--model",
        "m",
        "--suite",
        "s.json",
        "--out-dir",
        str(tmp_path),
        flag,
        value,
    ]
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2


def test_limits_accept_boundaries(no_model, tmp_path):
    out = tmp_path / "exists.natlas"
    out.mkdir()
    argv = ["capture", "--model", "m", "--prompt", "p", "--out", str(out)]
    assert cli.main([*argv, "--max-new-tokens", "128", "--max-prompt-tokens", "256"]) == 2


def test_capture_existing_out_exits_before_loading_model(no_model, tmp_path, capsys):
    out = tmp_path / "exists.natlas"
    out.mkdir()
    code = cli.main(["capture", "--model", "m", "--prompt", "p", "--out", str(out)])
    assert code == 2
    assert "already exists" in capsys.readouterr().err


def test_dtype_defaults_are_float32():
    p = cli.build_parser()
    cap = p.parse_args(["capture", "--model", "m", "--prompt", "p", "--out", "o.natlas"])
    suite = p.parse_args(["capture-suite", "--model", "m", "--suite", "s", "--out-dir", "d"])
    assert cap.dtype == suite.dtype == "float32"


@pytest.mark.parametrize(
    "statuses,code",
    [
        ({"a": "skipped-too-long"}, 1),
        ({"a": "skipped-too-long", "b": "captured"}, 0),
        ({"a": "skipped-existing"}, 0),
    ],
)
def test_suite_exit_code_reflects_statuses(monkeypatch, tmp_path, statuses, code):
    from neural_atlas.capture import suite

    monkeypatch.setattr(cli, "load_model", lambda *a, **k: (None, None))
    monkeypatch.setattr(suite, "load_suite", lambda p: [])
    monkeypatch.setattr(suite, "run_suite", lambda *a, **k: statuses)
    argv = ["capture-suite", "--model", "m", "--suite", "s", "--out-dir", str(tmp_path)]
    assert cli.main(argv) == code


def test_resolve_revision_from_hf_cache(tmp_path, monkeypatch):
    commit = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    repo = tmp_path / "hub" / "models--org--name"
    (repo / "snapshots" / commit).mkdir(parents=True)
    (repo / "snapshots" / commit / "config.json").write_text("{}")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(commit)
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.setenv(var, str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    import huggingface_hub.constants as hc

    monkeypatch.setattr(hc, "HF_HUB_CACHE", str(tmp_path / "hub"), raising=False)
    from transformers.utils import hub

    monkeypatch.setattr(hub, "TRANSFORMERS_CACHE", str(tmp_path / "hub"), raising=False)
    assert cli.resolve_revision("org/name", None) == commit
    assert cli.resolve_revision("org/name", "main") == commit


def test_resolve_revision_local_dir_returns_none(tmp_path):
    assert cli.resolve_revision(str(tmp_path), None) is None


def test_map_refuses_to_overwrite_without_force(no_model, tmp_path, capsys):
    out = tmp_path / "m.map.json"
    out.write_text("reviewed")
    assert cli.main(["map", "--model", "m", "--out", str(out)]) == 2
    assert "use --force" in capsys.readouterr().err
    assert out.read_text() == "reviewed"


def test_map_force_passes_the_overwrite_check(monkeypatch, tmp_path):
    out = tmp_path / "m.map.json"
    out.write_text("old")
    reached = []
    monkeypatch.setattr(
        cli,
        "load_model",
        lambda *a, **k: reached.append(1) or (_ for _ in ()).throw(ValueError("stop")),
    )
    assert cli.main(["map", "--model", "m", "--out", str(out), "--force"]) == 2
    assert reached


def test_map_missing_probes_file_is_a_clean_error(no_model, tmp_path, capsys):
    argv = ["map", "--model", "m", "--probes", str(tmp_path / "nope.json")]
    assert cli.main([*argv, "--out", str(tmp_path / "o.map.json")]) == 2
    assert capsys.readouterr().err.startswith("error:")
