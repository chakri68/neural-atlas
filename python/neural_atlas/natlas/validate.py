"""Validate a `.natlas` archive. Never raises on bad input: problems come back as messages."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from typing import Any

from jsonschema import Draft202012Validator

from neural_atlas.natlas.writer import load_schema

_READ_ERRORS = (
    zipfile.BadZipFile,
    OSError,
    zlib.error,
    EOFError,
    NotImplementedError,
    RuntimeError,
)
_BAD_JSON = (ValueError, KeyError, TypeError)
MAX_ENTRIES = 100_000
MAX_JSON = 64 * 1024 * 1024
MAX_TOTAL = 4 * 1024**3
MAX_HEADER = 1024 * 1024
MAX_SCHEMA_ERRORS = 5
_BLOCK = 1024 * 1024
REQUIRED = (
    "manifest.json",
    "model.json",
    "tokens.json",
    "events.json",
    "tensors/index.json",
    "stats.json",
    "checksums.json",
)
SCHEMAS = {
    "manifest.json": "manifest",
    "model.json": "model",
    "tokens.json": "tokens",
    "events.json": "events",
    "tensors/index.json": "tensor-index",
    "stats.json": "stats",
    "checksums.json": "checksums",
}
DTYPES = {  # index dtype -> (safetensors name, bytes per value)
    "float16": ("F16", 2),
    "bfloat16": ("BF16", 2),
    "float32": ("F32", 4),
    "float64": ("F64", 8),
}


def _safety(infos: list[zipfile.ZipInfo]) -> list[str]:
    out: list[str] = []
    if len(infos) > MAX_ENTRIES:
        out.append(f"too many entries: {len(infos)} > {MAX_ENTRIES}")
        return out
    seen: set[str] = set()
    for i in infos:
        name = i.filename
        if name in seen:
            out.append(f"duplicate entry name: {name!r}")
        seen.add(name)
        if name.startswith("/") or "\\" in name or ".." in PurePosixPath(name).parts:
            out.append(f"unsafe path: {name!r}")
        if i.flag_bits & 0x1:
            out.append(f"encrypted entry: {name!r}")
        if i.compress_type != zipfile.ZIP_STORED:
            out.append(
                f"{name!r}: compression method {i.compress_type} is not allowed (STORE only)"
            )
        if name.endswith(".json") and i.file_size > MAX_JSON:
            out.append(f"{name!r}: JSON entry is {i.file_size} bytes, over {MAX_JSON}")
    total = sum(i.file_size for i in infos)
    if total > MAX_TOTAL:
        out.append(f"total declared size {total} exceeds {MAX_TOTAL}")
    return out


def _sha256(z: zipfile.ZipFile, name: str) -> str:
    digest = hashlib.sha256()
    with z.open(name) as fh:
        while block := fh.read(_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def _checksums(z: zipfile.ZipFile, names: set[str]) -> list[str]:
    try:
        sums = json.loads(z.read("checksums.json"))
        entries = sums["entries"]
        if sums["algorithm"] != "sha256" or not isinstance(entries, dict):
            raise ValueError
    except (*_READ_ERRORS, *_BAD_JSON):
        return ["checksum: checksums.json is unreadable or not sha256"]
    out: list[str] = []
    for name in sorted(names - {"checksums.json"}):
        if name not in entries:
            out.append(f"checksum: no checksum listed for {name!r}")
            continue
        try:
            actual = _sha256(z, name)
        except _READ_ERRORS as e:
            out.append(f"checksum: cannot read {name!r}: {e}")
            continue
        if actual != entries[name]:
            out.append(f"checksum mismatch for {name!r}")
    for name in sorted(set(entries) - names):
        out.append(f"checksum: lists {name!r}, which is not in the archive")
    return out


def _load_json(z: zipfile.ZipFile, name: str, problems: list[str]) -> Any:
    try:
        return json.loads(z.read(name))
    except (*_READ_ERRORS, *_BAD_JSON) as e:
        problems.append(f"{name}: not valid JSON ({type(e).__name__})")
        return None


def _schema_problems(docs: dict[str, Any]) -> list[str]:
    out: list[str] = []
    manifest = docs.get("manifest.json")
    if isinstance(manifest, dict):
        if manifest.get("format") != "natlas":
            out.append(f"manifest.json: unknown format {manifest.get('format')!r}")
        version = manifest.get("schema_version")
        if not isinstance(version, str) or version.split(".")[0] != "1":
            out.append(f"schema_version {version!r} is unsupported (major must be 1)")
    for name, schema_name in SCHEMAS.items():
        if name not in docs:
            continue
        validator = Draft202012Validator(load_schema(schema_name))
        # Lazy: a hostile document can hold millions of errors; build only the first few.
        for e in itertools.islice(validator.iter_errors(docs[name]), MAX_SCHEMA_ERRORS):
            where = "/".join(map(str, e.path)) or "<root>"
            out.append(f"schema: {name} at {where}: {e.message[:200]}")
    return out


def _header(z: zipfile.ZipFile, entry: str) -> tuple[dict[str, Any] | None, int, str | None]:
    """Bounded safetensors header parse: (header, data_len, problem)."""
    size = z.getinfo(entry).file_size
    with z.open(entry) as fh:
        head = fh.read(8)
        if len(head) < 8:
            return None, 0, f"{entry}: header truncated (no length prefix)"
        hlen = int.from_bytes(head, "little")
        if hlen > MAX_HEADER or hlen > size - 8:
            return None, 0, f"{entry}: header length {hlen} is too large for the entry"
        try:
            header = json.loads(fh.read(hlen))
        except ValueError:
            return None, 0, f"{entry}: header is not valid JSON"
    if not isinstance(header, dict):
        return None, 0, f"{entry}: header is not an object"
    return header, size - 8 - hlen, None


def _check_chunk(z: zipfile.ZipFile, c: dict[str, Any]) -> list[str]:
    entry = c["entry"]
    try:
        header, data_len, bad = _header(z, entry)
    except KeyError:
        return [f"tensors/index.json lists {entry!r}, which is not in the archive"]
    except _READ_ERRORS as e:
        return [f"{entry}: cannot read header ({type(e).__name__})"]
    if bad or header is None:
        return [bad or f"{entry}: bad header"]
    desc = header.get(c["tensor"])
    if not isinstance(desc, dict):
        return [f"{entry}: header has no tensor {c['tensor']!r}"]
    out: list[str] = []
    shape = desc.get("shape")
    if shape != c["shape"]:
        out.append(f"{entry}: header shape {shape} disagrees with index shape {c['shape']}")
    if c["shape"][0] != c["position_end"] - c["position_start"]:
        out.append(f"{entry}: index shape {c['shape']} disagrees with its position range")
    st_name, nbytes = DTYPES.get(c["dtype"], (None, 0))
    if st_name is None or desc.get("dtype") != st_name:
        out.append(f"{entry}: header dtype {desc.get('dtype')!r} disagrees with {c['dtype']!r}")
    offsets = desc.get("data_offsets")
    ok = (
        isinstance(offsets, list)
        and len(offsets) == 2
        and all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)
        and 0 <= offsets[0] <= offsets[1] <= data_len
    )
    if not ok:
        out.append(f"{entry}: data offsets {offsets} are out of bounds (data is {data_len} bytes)")
    elif (
        isinstance(shape, list)
        and nbytes
        and all(isinstance(s, int) and s >= 0 for s in shape)
        and offsets[1] - offsets[0] != math.prod(shape) * nbytes
    ):
        out.append(f"{entry}: data size does not match shape {shape} and dtype")
    return out


def _tokens(tokens: list[dict[str, Any]]) -> tuple[list[str], int]:
    out: list[str] = []
    if [t["position"] for t in tokens] != list(range(len(tokens))):
        out.append("tokens: positions are not 0..N-1 in order")
    unrecorded = [i for i, t in enumerate(tokens) if not t["recorded"]]
    if unrecorded != ([len(tokens) - 1] if tokens else []):
        out.append(f"tokens: expected exactly one unrecorded token, the last; got {unrecorded}")
    return out, sum(1 for t in tokens if t["recorded"])


def _coverage(
    chunks: list[dict[str, Any]], components: list[dict[str, Any]], recorded: int
) -> list[str]:
    out: list[str] = []
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for c in chunks:
        groups.setdefault((c["kind"], c["layer"]), []).append(c)
    for comp in components:
        if (comp["kind"], comp["layer"]) not in groups:
            out.append(f"coverage: no chunks for {comp['kind']} layer {comp['layer']}")
    for (kind, layer), parts in sorted(groups.items()):
        nxt = 0
        for c in sorted(parts, key=lambda c: c["position_start"]):
            if c["position_start"] != nxt:
                out.append(f"coverage: {kind} layer {layer} has a gap or overlap at {nxt}")
                break
            nxt = c["position_end"]
        else:
            if nxt != recorded:
                out.append(f"coverage: {kind} layer {layer} ends at {nxt}, expected {recorded}")
    return out


def _deep(z: zipfile.ZipFile, docs: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for c in docs["tensors/index.json"]["chunks"]:
        out += _check_chunk(z, c)
    token_problems, recorded = _tokens(docs["tokens.json"])
    out += token_problems
    out += _coverage(
        docs["tensors/index.json"]["chunks"], docs["model.json"]["components"], recorded
    )
    return out


def _validate(z: zipfile.ZipFile) -> list[str]:
    infos = z.infolist()
    problems = _safety(infos)
    if problems:
        return problems
    names = {i.filename for i in infos}
    missing = [n for n in REQUIRED if n not in names]
    if missing:
        return [f"missing required entries: {', '.join(missing)}"]
    problems = _checksums(z, names)
    docs: dict[str, Any] = {}
    for name in SCHEMAS:
        doc = _load_json(z, name, problems)
        if doc is not None:
            docs[name] = doc
    schema = _schema_problems(docs)
    problems += schema
    if not schema and len(docs) == len(SCHEMAS):
        problems += _deep(z, docs)
    return problems


def validate_natlas(path: Path) -> list[str]:
    """Return a list of problems with the archive at ``path`` (empty means valid)."""
    try:
        with zipfile.ZipFile(path) as z:
            return _validate(z)
    except zipfile.BadZipFile as e:
        return [f"not a valid zip archive: {e}"]
    except OSError as e:
        return [f"cannot read {path}: {e}"]
    except Exception as e:  # noqa: BLE001 - defensive: hostile input must yield a message, not a crash
        return [f"validation failed unexpectedly: {type(e).__name__}: {e}"]
