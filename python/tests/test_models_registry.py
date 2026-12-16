import json
import shutil
from pathlib import Path

import pytest

from neural_atlas.natlas.testing import save_tiny_model
from neural_atlas.server.models import ModelNotUsable, ModelRegistry, PrepareError, UnknownModel

TINY: Path | None = None


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return save_tiny_model(tmp_path_factory.mktemp("tiny"))


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _hub_error(cls):
    import httpx2

    resp = httpx2.Response(401, request=httpx2.Request("GET", "https://huggingface.co/x"))
    return cls("nope", response=resp)


def _edit_config(folder: Path, **changes):
    cfg = json.loads((folder / "config.json").read_text())
    cfg.update(changes)
    (folder / "config.json").write_text(json.dumps(cfg))


@pytest.fixture
def root(tmp_path, tiny_dir):
    root = tmp_path / "root"
    root.mkdir()
    _copy(tiny_dir, root / "tiny-gemma")
    custom = _copy(tiny_dir, root / "custom")
    _edit_config(custom, auto_map={"AutoModel": "x.Y"})
    mix = _copy(tiny_dir, root / "mixtral")
    _edit_config(mix, model_type="mixtral")
    binonly = root / "binonly"
    binonly.mkdir()
    (binonly / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (binonly / "pytorch_model.bin").write_bytes(b"x")
    outside = tmp_path / "outside"
    _copy(tiny_dir, outside)
    (root / "escape").symlink_to(outside, target_is_directory=True)
    (root / "notamodel").mkdir()
    return root


def by_label(entries):
    return {e.label: e for e in entries}


def test_local_listing(root):
    reg = ModelRegistry([root], hf_cache=None)
    entries = reg.list()
    assert [e.label for e in entries] == sorted(e.label for e in entries)
    got = by_label(entries)
    assert set(got) == {"tiny-gemma", "custom", "mixtral", "binonly"}
    ok = got["tiny-gemma"]
    assert ok.usable and ok.reason is None and ok.source == "local"
    assert ok.family == "gemma" and ok.architecture == "gemma3_text"
    assert ok.num_layers == 3 and ok.size_bytes > 0
    assert got["custom"].reason == "needs custom code" and not got["custom"].usable
    assert got["mixtral"].reason == "architecture not supported"
    assert got["binonly"].reason == "needs safetensors weights"
    for e in entries:
        assert str(root) not in repr(e)


def test_ids_stable_and_resolve(root):
    reg = ModelRegistry([root], hf_cache=None)
    a = {e.label: e.id for e in reg.list()}
    b = {e.label: e.id for e in ModelRegistry([root], hf_cache=None).list()}
    assert a == b and all(i.startswith("local:") for i in a.values())
    r = reg.resolve(a["tiny-gemma"])
    assert r.path == (root / "tiny-gemma").resolve()
    assert r.model_id_for_metadata == "tiny-gemma" and r.revision is None


def test_unknown_ids(root):
    reg = ModelRegistry([root], hf_cache=None)
    for bad in ["local:../../etc", "local:000000000000", "nonsense", "hf:a/b@c", ""]:
        with pytest.raises(UnknownModel):
            reg.resolve(bad)


def test_root_itself_is_a_model(tiny_dir):
    reg = ModelRegistry([tiny_dir], hf_cache=None)
    (entry,) = reg.list()
    assert entry.usable and entry.label == tiny_dir.name


def test_list_loads_no_weights(root, monkeypatch):
    from transformers import AutoModelForCausalLM, PreTrainedModel

    def boom(*a, **k):
        raise AssertionError("weights loaded")

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", boom)
    monkeypatch.setattr(PreTrainedModel, "from_pretrained", boom)
    assert len(ModelRegistry([root], hf_cache=None).list()) == 4


def test_multimodal_reason(tmp_path, tiny_dir):
    d = _copy(tiny_dir, tmp_path / "mm")
    _edit_config(d, model_type="gemma3", text_config={"model_type": "gemma3_text"})
    (entry,) = ModelRegistry([d], hf_cache=None).list()
    assert not entry.usable and entry.reason == "multimodal models are not supported yet"


def test_missing_tokenizer(tmp_path, tiny_dir):
    d = _copy(tiny_dir, tmp_path / "nt")
    for f in list(d.glob("tokenizer*")) + list(d.glob("special_tokens*")):
        f.unlink()
    (entry,) = ModelRegistry([d], hf_cache=None).list()
    assert entry.reason == "needs tokenizer files"


def _fake_hub(
    cache: Path, tiny_dir: Path, repo="org/name", commit="a" * 40, shared_store=False
) -> Path:
    """Fake hub cache. With ``shared_store`` big files use the hub 2.x two-level layout:
    snapshot -> repo blobs -> cache-wide ``<cache>/blobs/<2hex>/<hash>``."""
    base = cache / f"models--{repo.replace('/', '--')}"
    snap = base / "snapshots" / commit
    blobs = base / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    snap.mkdir(parents=True, exist_ok=True)
    for f in tiny_dir.iterdir():
        blob = blobs / f"blob-{f.name}"
        if shared_store and f.suffix in (".safetensors", ".json") and f.name != "config.json":
            store = cache / "blobs" / "ab"
            store.mkdir(parents=True, exist_ok=True)
            real = store / f"hash-{f.name}"
            shutil.copy(f, real)
            blob.symlink_to(Path("../../blobs/ab") / real.name)
        else:
            shutil.copy(f, blob)
        (snap / f.name).unlink(missing_ok=True)
        (snap / f.name).symlink_to(Path("../../blobs") / blob.name)
    (base / "refs").mkdir(exist_ok=True)
    (base / "refs" / "main").write_text(commit)
    return snap


def test_hub_cache_listing(tmp_path, tiny_dir):
    cache = tmp_path / "hub"
    _fake_hub(cache, tiny_dir)
    reg = ModelRegistry([], hf_cache=cache)
    (e,) = reg.list()
    assert e.source == "hf" and e.label == "org/name" and e.usable
    assert e.id == f"hf:org/name@{'a' * 40}"
    assert e.size_bytes == sum(f.stat().st_size for f in tiny_dir.glob("*.safetensors"))
    r = reg.resolve(e.id)
    assert r.model_id_for_metadata == "org/name" and r.revision == "a" * 40
    assert r.path.name == "a" * 40


def test_hub_shared_blob_store_layout(tmp_path, tiny_dir):
    cache = tmp_path / "hub"
    _fake_hub(cache, tiny_dir, shared_store=True)
    (e,) = ModelRegistry([], hf_cache=cache).list()
    assert e.usable, e.reason
    assert e.size_bytes == sum(f.stat().st_size for f in tiny_dir.glob("*.safetensors"))


def test_hub_missing_cache_is_empty(tmp_path):
    assert ModelRegistry([], hf_cache=tmp_path / "nope").list() == []


@pytest.fixture
def hub_mocks(monkeypatch, tmp_path, tiny_dir):
    import huggingface_hub

    calls = {"snapshot": []}
    cache = tmp_path / "hub"
    state = {"cfg_type": "gemma3_text"}

    def fake_cfg(repo_id, filename, **kw):
        snap = cache / "models--org--name" / "snapshots" / ("b" * 40)
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "config.json").write_text(json.dumps({"model_type": state["cfg_type"]}))
        return str(snap / "config.json")

    def fake_snapshot(repo_id, **kw):
        calls["snapshot"].append((repo_id, kw))
        _fake_hub(cache, tiny_dir, commit="b" * 40)
        return str(cache / "models--org--name" / "snapshots" / ("b" * 40))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_cfg)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    return cache, calls, state


def test_prepare_downloads(hub_mocks):
    cache, calls, _ = hub_mocks
    msgs = []
    entry = ModelRegistry([], hf_cache=cache).prepare("org/name", msgs.append)
    assert entry.usable and entry.id == f"hf:org/name@{'b' * 40}"
    ((repo, kw),) = calls["snapshot"]
    assert repo == "org/name"
    assert kw["allow_patterns"] == ["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt"]
    assert kw["revision"] == "b" * 40
    assert msgs


def test_prepare_unsupported_aborts_before_weights(hub_mocks):
    cache, calls, state = hub_mocks
    state["cfg_type"] = "mixtral"
    with pytest.raises(PrepareError) as ei:
        ModelRegistry([], hf_cache=cache).prepare("org/name", lambda m: None)
    assert ei.value.code == "unsupported_model" and calls["snapshot"] == []


NOT_FOUND_MSG = (
    "No model called org/name on Hugging Face, or it is private. "
    "If it is private, run: hf auth login"
)


@pytest.mark.parametrize(
    "exc_name,code,msg",
    [
        (
            "GatedRepoError",
            "needs_login",
            "This model needs a Hugging Face login. Run: hf auth login",
        ),
        (
            "RepositoryNotFoundError",
            "not_found",
            NOT_FOUND_MSG,
        ),
    ],
)
def test_prepare_errors(hub_mocks, monkeypatch, exc_name, code, msg):
    import huggingface_hub
    from huggingface_hub import errors

    cache, calls, _ = hub_mocks
    exc = getattr(errors, exc_name)

    def raising(*a, **k):
        raise _hub_error(exc)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", raising)
    with pytest.raises(PrepareError) as ei:
        ModelRegistry([], hf_cache=cache).prepare("org/name", lambda m: None)
    assert ei.value.code == code and ei.value.message == msg
    assert calls["snapshot"] == []


def test_prepare_gated_during_snapshot(hub_mocks, monkeypatch):
    import huggingface_hub
    from huggingface_hub import errors

    cache, _, _ = hub_mocks

    def raising(*a, **k):
        raise _hub_error(errors.GatedRepoError)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", raising)
    with pytest.raises(PrepareError) as ei:
        ModelRegistry([], hf_cache=cache).prepare("org/name", lambda m: None)
    assert ei.value.code == "needs_login"


def test_prepare_generic_failure(hub_mocks, monkeypatch):
    import huggingface_hub

    cache, _, _ = hub_mocks
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda *a, **k: (_ for _ in ()).throw(OSError("disk"))
    )
    with pytest.raises(PrepareError) as ei:
        ModelRegistry([], hf_cache=cache).prepare("org/name", lambda m: None)
    assert ei.value.code == "download_failed" and "disk" not in ei.value.message


@pytest.mark.parametrize("bad", ["../etc", "a", "a/b/c", "-x/y", "org/na me", "/abs/path", "org/"])
def test_prepare_bad_repo_id(hub_mocks, bad):
    cache, calls, _ = hub_mocks
    with pytest.raises(PrepareError) as ei:
        ModelRegistry([], hf_cache=cache).prepare(bad, lambda m: None)
    assert ei.value.code == "bad_repo_id" and calls["snapshot"] == []


# ---- fix round 1 ----


def _write_cfg(folder: Path, text: str):
    (folder / "config.json").write_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "[1, 2]",
        '"str"',
        '{"model_type": ["llama"]}',
        '{"model_type": {"a": 1}}',
        '{"model_type": "llama", "text_config": 5, "auto_map": 1}',
        "[" * 100_000,
        '{"model_type": "llama", "pad": "' + "x" * (1024 * 1024 + 10) + '"}',
    ],
)
def test_hostile_configs_do_not_break_listing(tmp_path, tiny_dir, text):
    root = tmp_path / "r"
    root.mkdir()
    bad = _copy(tiny_dir, root / "bad")
    _copy(tiny_dir, root / "good")
    _write_cfg(bad, text)
    reg = ModelRegistry([root], hf_cache=None)
    got = by_label(reg.list())
    assert got["good"].usable
    assert not got["bad"].usable
    assert got["bad"].reason
    with pytest.raises(ModelNotUsable):
        reg.resolve(got["bad"].id)
    assert reg.resolve(got["good"].id)


def test_invalid_config_reason(tmp_path, tiny_dir):
    bad = _copy(tiny_dir, tmp_path / "bad")
    _write_cfg(bad, '{"model_type": ["x"]}')
    (e,) = ModelRegistry([bad], hf_cache=None).list()
    assert e.reason == "config.json is not a valid model config"


@pytest.mark.parametrize("value", [True, "3", 2.5, None])
def test_num_layers_rejects_non_int(tmp_path, tiny_dir, value):
    d = _copy(tiny_dir, tmp_path / "m")
    _edit_config(d, num_hidden_layers=value)
    (e,) = ModelRegistry([d], hf_cache=None).list()
    assert e.num_layers is None


def test_local_weight_symlink_outside(tmp_path, tiny_dir):
    root = tmp_path / "r"
    root.mkdir()
    d = _copy(tiny_dir, root / "m")
    w = next(d.glob("*.safetensors"))
    outside = tmp_path / "elsewhere.safetensors"
    shutil.move(w, outside)
    w.symlink_to(outside)
    (e,) = ModelRegistry([root], hf_cache=None).list()
    assert not e.usable and e.reason == "files link outside the model folder"
    assert e.size_bytes == 0


def test_local_tokenizer_symlink_outside(tmp_path, tiny_dir):
    root = tmp_path / "r"
    root.mkdir()
    d = _copy(tiny_dir, root / "m")
    t = d / "tokenizer.json"
    outside = tmp_path / "tok.json"
    shutil.move(t, outside)
    t.symlink_to(outside)
    (e,) = ModelRegistry([root], hf_cache=None).list()
    assert not e.usable and e.reason == "files link outside the model folder"


def test_hub_file_symlinked_outside_repo(tmp_path, tiny_dir):
    cache = tmp_path / "hub"
    snap = _fake_hub(cache, tiny_dir)
    outside = tmp_path / "secret.safetensors"
    outside.write_bytes(b"x" * 10)
    w = next(snap.glob("*.safetensors"))
    w.unlink()
    w.symlink_to(outside)
    (e,) = ModelRegistry([], hf_cache=cache).list()
    assert not e.usable and e.reason == "files link outside the model folder"


def test_tokenizer_config_auto_map(tmp_path, tiny_dir):
    d = _copy(tiny_dir, tmp_path / "m")
    tc = json.loads((d / "tokenizer_config.json").read_text())
    tc["auto_map"] = {"AutoTokenizer": ["x.Y", None]}
    (d / "tokenizer_config.json").write_text(json.dumps(tc))
    (e,) = ModelRegistry([d], hf_cache=None).list()
    assert not e.usable and e.reason == "needs custom code"


def test_prepare_not_found_message_mentions_private(hub_mocks, monkeypatch):
    import huggingface_hub
    from huggingface_hub import errors

    cache, _, _ = hub_mocks
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda *a, **k: (_ for _ in ()).throw(_hub_error(errors.RepositoryNotFoundError)),
    )
    with pytest.raises(PrepareError) as ei:
        ModelRegistry([], hf_cache=cache).prepare("org/name", lambda m: None)
    assert ei.value.code == "not_found"
    assert ei.value.message == (
        "No model called org/name on Hugging Face, or it is private. "
        "If it is private, run: hf auth login"
    )


def test_prepare_rejects_bad_commit(hub_mocks, monkeypatch, tmp_path):
    import huggingface_hub

    cache, calls, _ = hub_mocks
    evil = tmp_path / "snapshots" / "..evil"
    evil.mkdir(parents=True)
    (evil / "config.json").write_text('{"model_type": "llama"}')
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **k: str(evil / "config.json")
    )
    with pytest.raises(PrepareError) as ei:
        ModelRegistry([], hf_cache=cache).prepare("org/name", lambda m: None)
    assert ei.value.code == "download_failed" and calls["snapshot"] == []


def test_prepare_oversized_config_unsupported(hub_mocks, monkeypatch):
    import huggingface_hub

    cache, calls, _ = hub_mocks
    real = huggingface_hub.hf_hub_download

    def big(*a, **k):
        p = Path(real(*a, **k))
        p.write_text("[" * 100_000)
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", big)
    with pytest.raises(PrepareError) as ei:
        ModelRegistry([], hf_cache=cache).prepare("org/name", lambda m: None)
    assert ei.value.code == "unsupported_model" and calls["snapshot"] == []
