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


def _read_config(folder: Path) -> dict | None:
    try:
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cfg if isinstance(cfg, dict) else None


def unsupported_reason(cfg: dict) -> str | None:
    """Why the config's architecture cannot be used, or None when it is supported."""
    if "auto_map" in cfg:
        return "needs custom code"
    if cfg.get("model_type") in SUPPORTED_MODEL_TYPES:
        return None
    if isinstance(cfg.get("text_config"), dict):
        return "multimodal models are not supported yet"
    return "architecture not supported"


def _safetensors_size(folder: Path) -> int:
    seen: set[Path] = set()
    total = 0
    for f in folder.glob("*.safetensors"):
        try:
            real = f.resolve(strict=True)
            if real not in seen:
                seen.add(real)
                total += real.stat().st_size
        except OSError:
            continue
    return total


def _inspect(folder: Path, cfg: dict) -> dict:
    """Usability facts for a folder, from ``config.json`` and file names only."""
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    layers = cfg.get("num_hidden_layers", text_cfg.get("num_hidden_layers"))
    mtype = cfg.get("model_type")
    size = _safetensors_size(folder)
    reason = unsupported_reason(cfg)
    if reason is None and size == 0:
        reason = "needs safetensors weights"
    if reason is None and not any((folder / n).is_file() for n in _TOKENIZER_FILES):
        reason = "needs tokenizer files"
    return {
        "architecture": mtype if isinstance(mtype, str) else None,
        "family": SUPPORTED_MODEL_TYPES.get(mtype) if isinstance(mtype, str) else None,
        "num_layers": layers if isinstance(layers, int) else None,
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
            cfg = _read_config(real)
            if cfg is None:
                continue
            ident = "local:" + hashlib.sha1(str(real).encode()).hexdigest()[:12]
            entry = ModelEntry(id=ident, label=real.name, source="local", **_inspect(real, cfg))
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
        for repo in info.repos:
            if repo.repo_type != "model" or not repo.revisions:
                continue
            rev = max(repo.revisions, key=lambda r: (r.last_modified, r.commit_hash))
            snap = Path(rev.snapshot_path)
            cfg = _read_config(snap)
            if cfg is None:
                continue
            entry = ModelEntry(
                id=f"hf:{repo.repo_id}@{rev.commit_hash}",
                label=repo.repo_id,
                source="hf",
                **_inspect(snap, cfg),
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
                return PrepareError("not_found", f"No model called {repo_id} on Hugging Face.")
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
        cfg = _read_config(config_path.parent)
        if cfg is None:
            raise PrepareError("unsupported_model", "This model's configuration could not be read.")
        reason = unsupported_reason(cfg)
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
