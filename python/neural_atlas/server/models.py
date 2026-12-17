"""Registry of models a user may capture with.

Models come only from authorised local folders and the Hugging Face hub cache. Clients refer to
them by opaque id; paths never leave this module. Listing reads ``config.json`` and file sizes
only, and never loads weights.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from neural_atlas.adapters.gated_mlp import SUPPORTED_MODEL_TYPES

ALLOW_PATTERNS = ["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt"]
_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "vocab.json", "tokenizer_config.json")
LOGIN_MESSAGE = "This model needs a Hugging Face login. Run: hf auth login"


class UnknownModel(KeyError):
    """The id was not produced by ``ModelRegistry.list()``."""


class ModelNotUsable(Exception):
    """The id is known but the model cannot be captured with; ``reason`` says why."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class PrepareError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ModelEntry:
    id: str
    label: str
    source: Literal["local", "hf"]
    architecture: str | None
    family: str | None
    num_layers: int | None
    size_bytes: int
    usable: bool
    reason: str | None


@dataclass
class ResolvedModel:
    path: Path
    model_id_for_metadata: str
    revision: str | None


MAX_JSON_BYTES = 1024 * 1024
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
INVALID_CONFIG = "config.json is not a valid model config"
ESCAPES = "files link outside the model folder"


def _read_json(path: Path):
    """Parse a small JSON file, or None when missing, oversized, hostile or malformed."""
    try:
        with open(path, "rb") as f:
            raw = f.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            return None
        return json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError):  # UnicodeDecodeError is a ValueError
        return None


def _read_config(folder: Path) -> dict | None:
    cfg = _read_json(folder / "config.json")
    return cfg if isinstance(cfg, dict) else None


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def unsupported_reason(cfg: dict) -> str | None:
    """Why the config's architecture cannot be used, or None when it is supported."""
    mtype = cfg.get("model_type")
    if not isinstance(mtype, str):
        return INVALID_CONFIG
    if "auto_map" in cfg:
        return "needs custom code"
    if mtype in SUPPORTED_MODEL_TYPES:
        return None
    if isinstance(cfg.get("text_config"), dict):
        return "multimodal models are not supported yet"
    return "architecture not supported"


def _contained(path: Path, boundary: Path) -> bool:
    try:
        return path.resolve(strict=True).is_relative_to(boundary)
    except (OSError, RuntimeError):
        return False


def _safetensors_size(folder: Path, boundary: Path) -> int:
    seen: set[Path] = set()
    total = 0
    for f in folder.glob("*.safetensors"):
        try:
            real = f.resolve(strict=True)
            if real.is_relative_to(boundary) and real not in seen:
                seen.add(real)
                total += real.stat().st_size
        except OSError:
            continue
    return total


def _inspect(folder: Path, boundary: Path, check_all: bool = False) -> dict:
    """Usability facts for a folder, from small JSON files and file names only.

    Every file read or counted must resolve under ``boundary``; with ``check_all`` every file
    in the folder is checked (hub snapshots).
    """
    empty = {
        "architecture": None,
        "family": None,
        "num_layers": None,
        "size_bytes": 0,
        "usable": False,
    }
    try:
        names = sorted(p for p in folder.iterdir() if p.name != ".")
    except OSError:
        return {**empty, "reason": INVALID_CONFIG}
    if check_all:
        to_check = names
    else:
        to_check = [
            p
            for p in names
            if p.suffix == ".safetensors" or p.name in (*_TOKENIZER_FILES, "config.json")
        ]
    if any(not _contained(p, boundary) for p in to_check):
        return {**empty, "reason": ESCAPES}
    cfg = _read_config(folder)
    if cfg is None:
        return {**empty, "reason": INVALID_CONFIG}
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    layers = cfg.get("num_hidden_layers", text_cfg.get("num_hidden_layers"))
    mtype = cfg.get("model_type")
    size = _safetensors_size(folder, boundary)
    reason = unsupported_reason(cfg)
    if reason is None:
        tok_cfg = _read_json(folder / "tokenizer_config.json")
        if isinstance(tok_cfg, dict) and "auto_map" in tok_cfg:
            reason = "needs custom code"
    if reason is None and size == 0:
        reason = "needs safetensors weights"
    if reason is None and not any((folder / n).is_file() for n in _TOKENIZER_FILES):
        reason = "needs tokenizer files"
    is_str = isinstance(mtype, str)
    return {
        "architecture": mtype if is_str else None,
        "family": SUPPORTED_MODEL_TYPES.get(mtype) if is_str else None,
        "num_layers": layers if _is_int(layers) else None,
        "size_bytes": size,
        "usable": reason is None,
        "reason": reason,
    }


class ModelRegistry:
    def __init__(self, roots: list[Path], hf_cache: Path | None):
        self.roots = [Path(r) for r in roots]
        self.hf_cache = Path(hf_cache) if hf_cache is not None else None

    # -- scanning -----------------------------------------------------------------------------

    def _scan(self) -> list[tuple[ModelEntry, ResolvedModel]]:
        found: dict[str, tuple[ModelEntry, ResolvedModel]] = {}
        for root in self.roots:
            for entry, resolved in self._scan_root(root):
                found.setdefault(entry.id, (entry, resolved))
        for entry, resolved in self._scan_hub():
            found.setdefault(entry.id, (entry, resolved))
        return sorted(found.values(), key=lambda t: (t[0].label, t[0].id))

    def _scan_root(self, root: Path):
        try:
            real_root = root.resolve(strict=True)
        except OSError:
            return
        if not real_root.is_dir():
            return
        try:
            children = sorted(real_root.iterdir())
        except OSError:
            return
        for folder in [real_root, *children]:
            try:
                real = folder.resolve(strict=True)
            except OSError:
                continue
            if not real.is_dir() or not (real == real_root or real.is_relative_to(real_root)):
                continue
            if not (real / "config.json").exists():
                continue
            ident = "local:" + hashlib.sha1(str(real).encode()).hexdigest()[:12]
            entry = ModelEntry(
                id=ident, label=real.name, source="local", **_inspect(real, real_root)
            )
            yield entry, ResolvedModel(real, real.name, None)

    def _scan_hub(self):
        if self.hf_cache is None:
            return
        from huggingface_hub import scan_cache_dir
        from huggingface_hub.errors import CacheNotFound

        try:
            info = scan_cache_dir(self.hf_cache)
        except (CacheNotFound, OSError):  # no cache yet: nothing to list
            return
        real_cache = self.hf_cache.resolve()
        for repo in info.repos:
            if repo.repo_type != "model" or not repo.revisions:
                continue
            rev = max(repo.revisions, key=lambda r: (r.last_modified, r.commit_hash))
            snap = Path(rev.snapshot_path)
            if not (snap / "config.json").exists():
                continue
            # hub 2.x links big files into a cache-wide blob store, so the cache root is the
            # boundary, not the repo dir.
            facts = (
                _inspect(snap, real_cache, check_all=True)
                if snap.resolve().is_relative_to(real_cache)
                else {**_inspect(snap, real_cache), "usable": False, "reason": ESCAPES}
            )
            entry = ModelEntry(
                id=f"hf:{repo.repo_id}@{rev.commit_hash}",
                label=repo.repo_id,
                source="hf",
                **facts,
            )
            yield entry, ResolvedModel(snap, repo.repo_id, rev.commit_hash)

    # -- public API ---------------------------------------------------------------------------

    def list(self) -> list[ModelEntry]:
        return [e for e, _ in self._scan()]

    def resolve(self, id: str) -> ResolvedModel:
        for entry, resolved in self._scan():
            if entry.id == id:
                if not entry.usable:
                    raise ModelNotUsable(entry.reason or "not usable")
                return resolved
        raise UnknownModel(id)

    def prepare(self, repo_id: str, progress_cb: Callable[[str], None]) -> ModelEntry:
        """Download a hub model after explicit consent. Rejects unsupported types first."""
        import huggingface_hub as hub
        from huggingface_hub import errors

        if not _REPO_ID.match(repo_id or ""):
            raise PrepareError("bad_repo_id", "That doesn't look like a Hugging Face repo id.")
        cache = str(self.hf_cache) if self.hf_cache is not None else None

        def translate(exc: Exception) -> PrepareError:
            if isinstance(exc, errors.GatedRepoError):
                return PrepareError("needs_login", LOGIN_MESSAGE)
            if isinstance(exc, errors.RepositoryNotFoundError):
                return PrepareError(
                    "not_found",
                    f"No model called {repo_id} on Hugging Face, or it is private. "
                    "If it is private, run: hf auth login",
                )
            return PrepareError(
                "download_failed",
                "The download did not finish. Check your connection and try again.",
            )

        progress_cb(f"Checking {repo_id}")
        try:
            config_path = Path(hub.hf_hub_download(repo_id, "config.json", cache_dir=cache))
        except Exception as exc:
            raise translate(exc) from exc
        commit = config_path.parent.name
        if not _COMMIT.match(commit):
            raise PrepareError("download_failed", "Hugging Face returned an unexpected revision.")
        cfg = _read_config(config_path.parent)
        reason = unsupported_reason(cfg) if cfg is not None else INVALID_CONFIG
        if reason is not None:
            raise PrepareError("unsupported_model", f"This model can't be used: {reason}.")
        progress_cb(f"Downloading {repo_id}")
        try:
            hub.snapshot_download(
                repo_id, revision=commit, cache_dir=cache, allow_patterns=ALLOW_PATTERNS
            )
        except Exception as exc:
            raise translate(exc) from exc
        progress_cb("Download complete")
        wanted = f"hf:{repo_id}@{commit}"
        for entry, _ in self._scan():
            if entry.id == wanted:
                return entry
        raise PrepareError("download_failed", "The download finished but the model was not found.")
