"""The ``natlas-map`` file: build, write, read and rename (spec "Map file").

A map is JSON validated by ``packages/trace-schema/schema/natlas-map.schema.json``. Per-neuron
arrays are base64, in point order (layer, then index): ``part`` uint8, ``uv`` little-endian
int16 pairs / 32767, ``confidence`` uint8 / 255. Reading checks every length, id and value range
against the header before decoding, so a hostile file is rejected without allocating anything
the size of its claimed point count.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from ..natlas.writer import load_schema
from .cluster import K_LIST, cluster
from .naming import auto_name, part_stats
from .probes import Probe

FORMAT = "natlas-map"
VERSION = 1
TOPK = 3
MAX_NEURONS = 1 << 23  # 8,388,608: matches the schema's string caps
MAX_FILE_BYTES = 64 * 1024 * 1024
NAME_MAX = 200
_UV_SCALE = 32767


class MapError(ValueError):
    """A map file that is malformed, inconsistent or hostile."""


@dataclass
class MapData:
    model: dict  # {"id", "revision", "kind": "mlp", "widths"}
    probe_set: dict  # {"id", "sha256", "count"}
    settings: dict  # {"k", "seed", "ari", "topk"}
    parts: list[dict]
    part: np.ndarray  # uint8 [n]
    uv: np.ndarray  # float32 [n, 2] in [-1, 1]
    confidence: np.ndarray  # float32 [n] in [0, 1]


def model_slug(model_id: str) -> str:
    """File-name slug for a model: the last path or hub component, lower-case."""
    last = [p for p in re.split(r"[\\/]", model_id) if p]
    slug = re.sub(r"[^a-z0-9._-]+", "-", last[-1].lower()).strip("-.") if last else ""
    return slug or "model"


_validator: Draft202012Validator | None = None


def _schema() -> Draft202012Validator:
    global _validator
    if _validator is None:
        _validator = Draft202012Validator(load_schema("natlas-map"))
    return _validator


def _b64len(nbytes: int) -> int:
    return 4 * ((nbytes + 2) // 3)


def _decode(text: str, nbytes: int, dtype: str) -> np.ndarray:
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as e:
        raise MapError(f"bad base64: {e}") from None
    if len(raw) != nbytes:
        raise MapError("decoded length does not match the point count")
    return np.frombuffer(raw, dtype=dtype)


def _point_count(widths: Sequence[int | None]) -> int:
    return sum(w for w in widths if w)


def _check_header(doc: dict) -> int:
    """Schema plus cross-field checks that need no decoding. Returns the point count."""
    errors = sorted(_schema().iter_errors(doc), key=lambda e: list(e.absolute_path))
    if errors:
        e = errors[0]
        where = "/".join(str(p) for p in e.absolute_path) or "(root)"
        raise MapError(f"schema: {where}: {e.message[:200]}")
    widths = doc["model"]["widths"]
    n = _point_count(widths)
    if n == 0 or n > MAX_NEURONS:
        raise MapError(f"point count {n} is out of range")
    parts = doc["parts"]
    if [p["id"] for p in parts] != list(range(len(parts))):
        raise MapError("part ids must be 0..parts-1 in order")
    if doc["settings"]["k"] != len(parts) - 1:
        raise MapError("settings.k must equal the number of parts minus the Quiet part")
    if any(len(p["blocks"]) != len(widths) for p in parts):
        raise MapError("each part's blocks must have one count per layer")
    if sum(p["size"] for p in parts) != n:
        raise MapError("part sizes do not add up to the point count")
    nb = doc["neurons"]
    for key, nbytes in (("part", n), ("uv", 4 * n), ("confidence", n)):
        if len(nb[key]) != _b64len(nbytes):
            raise MapError(f"neurons.{key} length does not match the point count")
    return n


def _from_doc(doc: dict) -> MapData:
    n = _check_header(doc)
    nb = doc["neurons"]
    part = _decode(nb["part"], n, "u1")
    uv16 = _decode(nb["uv"], 4 * n, "<i2")
    conf = _decode(nb["confidence"], n, "u1")
    parts = doc["parts"]
    if part.size and int(part.max()) >= len(parts):
        raise MapError("a part id is not below the number of parts")
    if (uv16 == -32768).any():
        raise MapError("uv value out of range")
    widths = doc["model"]["widths"]
    layer_of = np.repeat(np.arange(len(widths)), [w or 0 for w in widths])
    L = len(widths)
    hist = np.bincount(part.astype(np.int64) * L + layer_of, minlength=len(parts) * L)
    hist = hist.reshape(len(parts), L)
    for p, h in zip(parts, hist, strict=True):
        if p["size"] != int(h.sum()) or p["blocks"] != h.tolist():
            raise MapError(f"part {p['id']}: size or blocks do not match its neurons")
    return MapData(
        model=doc["model"],
        probe_set=doc["probe_set"],
        settings=doc["settings"],
        parts=parts,
        part=part.astype(np.uint8),
        uv=(uv16.astype(np.float32) / np.float32(_UV_SCALE)).reshape(n, 2),
        confidence=conf.astype(np.float32) / np.float32(255),
    )


def _reject_constant(c: str):
    raise MapError(f"non-finite number {c} in map")


def parse_map(raw: bytes) -> MapData:
    """Parse and fully check map bytes. Raises ``MapError``."""
    if len(raw) > MAX_FILE_BYTES:
        raise MapError("map file is too large")
    try:
        doc = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise MapError(f"not JSON: {e}") from None
    if not isinstance(doc, dict):
        raise MapError("a map must be a JSON object")
    return _from_doc(doc)


def read_map(path: str | Path) -> MapData:
    p = Path(path)
    try:
        if p.stat().st_size > MAX_FILE_BYTES:
            raise MapError("map file is too large")
        raw = p.read_bytes()
    except OSError as e:
        raise MapError(f"cannot read {p}: {e.strerror}") from None
    return parse_map(raw)


def _encode(data: MapData) -> dict:
    n = _point_count(data.model.get("widths") or [])
    part = np.asarray(data.part)
    uv = np.asarray(data.uv, dtype=np.float64)
    conf = np.asarray(data.confidence, dtype=np.float64)
    if part.shape != (n,) or uv.shape != (n, 2) or conf.shape != (n,):
        raise MapError("per-neuron arrays must match the point count")
    if not (np.isfinite(uv).all() and np.isfinite(conf).all()):
        raise MapError("uv and confidence must be finite")
    if (np.abs(uv) > 1 + 1e-6).any() or (conf < 0).any() or (conf > 1 + 1e-6).any():
        raise MapError("uv must lie in [-1, 1] and confidence in [0, 1]")
    if part.size and int(part.max()) >= len(data.parts):
        raise MapError("a part id is not below the number of parts")
    uv16 = np.clip(np.rint(uv * _UV_SCALE), -_UV_SCALE, _UV_SCALE).astype("<i2")
    conf8 = np.clip(np.rint(conf * 255), 0, 255).astype(np.uint8)

    def b64(a: np.ndarray) -> str:
        return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")

    return {
        "format": FORMAT,
        "version": VERSION,
        "model": data.model,
        "probe_set": data.probe_set,
        "settings": data.settings,
        "parts": data.parts,
        "neurons": {
            "part": b64(part.astype(np.uint8)),
            "uv": b64(uv16),
            "confidence": b64(conf8),
        },
    }


def _dump(doc: dict) -> bytes:
    text = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return text.encode("utf-8") + b"\n"


def write_map(path: str | Path, data: MapData) -> None:
    """Check ``data`` exactly as ``read_map`` would, then write it atomically (temp file,
    fsync, rename). Nothing is written if a check fails."""
    try:
        raw = _dump(_encode(data))
    except ValueError as e:  # includes MapError and allow_nan failures
        raise MapError(str(e)) from None
    parse_map(raw)  # the same checks a reader makes
    out = Path(path)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with tmp.open("wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def set_names(path: str | Path, names: Mapping[int, str], approve_all: bool = False) -> MapData:
    """Set reviewed names: each given part gets ``name`` and ``reviewed: true``; with
    ``approve_all`` every part is marked reviewed, and a part without a name takes its auto
    name as its name. ``auto_name`` is never changed."""
    data = read_map(path)
    by_id = {p["id"]: p for p in data.parts}
    for pid, name in names.items():
        if pid not in by_id:
            raise MapError(f"no part {pid}")
        name = name.strip()
        if not name or len(name) > NAME_MAX:
            raise MapError(f"part {pid}: a name must be 1..{NAME_MAX} characters")
    for pid, name in names.items():
        by_id[pid]["name"] = name.strip()
        by_id[pid]["reviewed"] = True
    if approve_all:  # a reviewed part always has a name: keep the auto name if none was given
        for p in data.parts:
            if p["name"] is None:
                p["name"] = p["auto_name"]
            p["reviewed"] = True
    write_map(path, data)
    return data


def build_map(
    profiles,
    probes: Sequence[Probe],
    *,
    model_id: str,
    revision: str | None,
    probe_set_id: str,
    probe_sha256: str,
    k_list: Sequence[int] = K_LIST,
    seed: int = 0,
    on_stage: Callable[[str, int | None], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> MapData:
    """Cluster complete profiles and name the parts. ``on_stage`` receives
    ``("clustering", k)`` per candidate k and then ``("naming", None)``. Raises
    ``MappingCancelled`` if ``should_stop`` fires. Every part is unreviewed."""
    c = cluster(
        profiles,
        k_list,
        seed,
        on_stage=None if on_stage is None else (lambda k: on_stage("clustering", k)),
        should_stop=should_stop,
    )
    if on_stage is not None:
        on_stage("naming", None)
    n_parts = c.k + 1
    stats = part_stats(
        c.part,
        n_parts,
        c.z,
        profiles.widths,
        probes,
        profiles.top_pairs,
        profiles.token_strings,
    )
    parts = []
    for s in stats:
        quiet = s["id"] == c.k
        parts.append(
            {
                "id": s["id"],
                "auto_name": auto_name(s["tag_lift"], s["top_tokens"], quiet=quiet),
                "name": None,
                "reviewed": False,
                **{k: s[k] for k in ("size", "blocks", "tag_lift", "top_prompts", "top_tokens")},
            }
        )
    return MapData(
        model={
            "id": model_id,
            "revision": revision,
            "kind": "mlp",
            "widths": list(profiles.widths),
        },
        probe_set={"id": probe_set_id, "sha256": probe_sha256, "count": len(probes)},
        settings={"k": c.k, "seed": seed, "ari": round(c.ari, 4), "topk": TOPK},
        parts=parts,
        part=c.part,
        uv=c.uv,
        confidence=c.confidence,
    )
