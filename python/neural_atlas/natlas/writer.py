"""Write a capture as an immutable `.natlas` ZIP archive (spec section 8)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
import zipfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from neural_atlas.capture.generate import CaptureResult
from neural_atlas.natlas.chunks import ChunkInfo
from neural_atlas.natlas.stats_json import build_stats

SCHEMA_VERSION = "1.0.0"
LAYOUT_VERSION = "1"
FIXED_DATE = (1980, 1, 1, 0, 0, 0)
FILES = {
    "model": "model.json",
    "tokens": "tokens.json",
    "events": "events.json",
    "tensors": "tensors/index.json",
    "stats": "stats.json",
    "checksums": "checksums.json",
}
SEMANTICS = "input to down_proj: act(gate_proj(x)) * up_proj(x)"
SCHEMA_NAMES = (
    "manifest",
    "model",
    "tokens",
    "events",
    "tensor-index",
    "stats",
    "checksums",
)
# python/neural_atlas/natlas/writer.py -> repo root is parents[3]
SCHEMA_DIR = Path(__file__).resolve().parents[3] / "packages/trace-schema/schema"
_BLOCK = 1024 * 1024


def load_schema(name: str) -> dict:
    """Load `<name>.schema.json` from the shared trace-schema package."""
    path = SCHEMA_DIR / f"{name}.schema.json"
    if not SCHEMA_DIR.is_dir():
        raise FileNotFoundError(
            f"trace-schema folder not found at {SCHEMA_DIR}; "
            "run from a full neural-atlas checkout (packages/trace-schema/schema)"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _zinfo(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=FIXED_DATE)
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = 0o644 << 16
    return info


def _add_bytes(zf: zipfile.ZipFile, sums: dict[str, str], name: str, data: bytes) -> None:
    zf.writestr(_zinfo(name), data)
    sums[name] = hashlib.sha256(data).hexdigest()


def _canonical_header(src: Any) -> bytes:
    """Re-emit a safetensors header with sorted metadata (the library's order is random)."""
    size = int.from_bytes(src.read(8), "little")
    header = json.loads(src.read(size))
    if "__metadata__" in header:
        header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw


def _add_file(zf: zipfile.ZipFile, sums: dict[str, str], name: str, path: Path) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as src, zf.open(_zinfo(name), "w", force_zip64=True) as dst:
        head = _canonical_header(src)
        digest.update(head)
        dst.write(head)
        while block := src.read(_BLOCK):
            digest.update(block)
            dst.write(block)
    sums[name] = digest.hexdigest()


def _pack_entries(
    zf: zipfile.ZipFile, jsons: dict[str, bytes], chunks: list[ChunkInfo], stats: bytes
) -> None:
    sums: dict[str, str] = {}
    for name in ("manifest.json", "model.json", "tokens.json", "events.json", "tensors/index.json"):
        _add_bytes(zf, sums, name, jsons[name])
    for c in chunks:
        _add_file(zf, sums, c.entry, c.path)
    _add_bytes(zf, sums, "stats.json", stats)
    _add_bytes(zf, sums, "checksums.json", _dump({"algorithm": "sha256", "entries": sums}))


TEMP_PREFIX = ".natlas-tmp-"


class NatlasValidationError(ValueError):
    """The archive built for publishing failed validation; nothing was published."""

    def __init__(self, path: Path, problems: list[str]):
        self.problems = problems
        listed = "\n".join(f"  - {p}" for p in problems)
        super().__init__(f"refusing to publish {path}: the archive failed validation:\n{listed}")


def temp_prefix(out_path: Path) -> str:
    """Name prefix of the temp file and chunk folder used while writing ``out_path``."""
    return f"{TEMP_PREFIX}{Path(out_path).name}."


def remove_stale_temps(out_path: Path) -> list[Path]:
    """Delete temp files and folders a hard-killed capture left for ``out_path``."""
    out_path = Path(out_path)
    if not out_path.parent.is_dir():
        return []
    prefix = temp_prefix(out_path)
    removed = []
    for p in out_path.parent.iterdir():
        if not p.name.startswith(prefix):
            continue
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
        removed.append(p)
    return removed


def _public_mode() -> int:
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def write_natlas(
    result: CaptureResult,
    out_path: Path,
    metadata: dict[str, Any],
    *,
    trace_id: str | None = None,
    created_at: str | None = None,
) -> Path:
    """Pack ``result`` (captured with a chunk sink) into ``out_path`` atomically.

    ``metadata`` supplies provenance, model, runtime, capture and text. The archive is built in
    a temp file next to the destination, validated, and renamed into place, so a failure (or an
    archive that fails validation) leaves nothing.
    """
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} already exists")
    if result.chunks is None:
        raise ValueError("write_natlas needs a capture made with a chunk sink (result.chunks)")
    chunks = sorted(result.chunks, key=lambda c: (c.kind, c.layer, c.position_start))
    storage_dtype = chunks[0].dtype if chunks else "float16"

    manifest = {
        "format": "natlas",
        "schema_version": SCHEMA_VERSION,
        "trace_id": trace_id or str(uuid.uuid4()),
        "status": "complete",
        "provenance": metadata["provenance"],
        "created_at": created_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "model": metadata["model"],
        "runtime": metadata["runtime"],
        "capture": {
            "tensor_kinds": sorted({c.kind for c in chunks}) or ["mlp.intermediate"],
            "storage_dtype": storage_dtype,
            "batch_size": 1,
            "use_cache": True,
            "decoding": "greedy",
            "stop_reason": result.stop_reason,
            **metadata["capture"],
        },
        "text": metadata["text"],
        "layout_version": LAYOUT_VERSION,
        "files": dict(FILES),
    }
    model = {"components": [{**p.describe(), "semantics": SEMANTICS} for p in result.points]}
    index = {
        "chunks": [
            {
                "kind": c.kind,
                "layer": c.layer,
                "entry": c.entry,
                "tensor": "values",
                "position_start": c.position_start,
                "position_end": c.position_end,
                "shape": list(c.shape),
                "dtype": c.dtype,
            }
            for c in chunks
        ]
    }
    jsons = {
        "manifest.json": _dump(manifest),
        "model.json": _dump(model),
        "tokens.json": _dump([asdict(t) for t in result.tokens]),
        "events.json": _dump([asdict(e) for e in result.events]),
        "tensors/index.json": _dump(index),
    }
    stats = _dump(build_stats(chunks, result.tokens))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=temp_prefix(out_path), suffix=".tmp", dir=out_path.parent
    )
    tmp = Path(tmp_name)
    try:
        os.fchmod(fd, _public_mode())  # mkstemp makes 0600; a published archive is world-readable
        with os.fdopen(fd, "wb") as fh, zipfile.ZipFile(fh, "w", zipfile.ZIP_STORED) as zf:
            _pack_entries(zf, jsons, chunks, stats)
        from neural_atlas.natlas.validate import validate_natlas  # validate imports this module

        problems = validate_natlas(tmp)
        if problems:
            raise NatlasValidationError(out_path, problems)
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out_path
