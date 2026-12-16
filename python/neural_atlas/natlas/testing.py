"""Helpers that derive corrupt `.natlas` copies from a valid one (tests and fixtures)."""

from __future__ import annotations

import hashlib
import json
import warnings
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from neural_atlas.natlas.writer import FIXED_DATE


def _info(name: str, compress: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=FIXED_DATE)
    info.compress_type = compress
    info.external_attr = 0o644 << 16
    return info


def rewrite_archive(
    src: Path,
    dst: Path,
    *,
    replace: dict[str, bytes] | None = None,
    drop: Iterable[str] = (),
    add: Iterable[tuple[str, bytes]] = (),
    compress: Iterable[str] = (),
    recompute_checksums: bool = True,
) -> Path:
    """Copy ``src`` to ``dst`` changing entries.

    ``replace`` swaps entry bytes, ``drop`` removes entries, ``add`` appends ``(name, bytes)``
    before checksums.json (a name may repeat an existing one, giving a duplicate entry),
    ``compress`` names entries to store with DEFLATE. With ``recompute_checksums`` the
    checksums.json is rebuilt from the final entries (and not listed for ``add``-ed duplicates
    beyond the last copy); otherwise it is copied through.
    """
    replace = replace or {}
    drop = set(drop)
    compress = set(compress)
    with zipfile.ZipFile(src) as z:
        entries = [(i.filename, replace.get(i.filename, z.read(i))) for i in z.infolist()]
    checks = [(n, d) for n, d in entries if n == "checksums.json"]
    body = [(n, d) for n, d in entries if n != "checksums.json" and n not in drop]
    body += list(add)
    if recompute_checksums:
        sums = {n: hashlib.sha256(d).hexdigest() for n, d in body}
        raw = json.dumps({"algorithm": "sha256", "entries": sums}, separators=(",", ":")).encode()
        checks = [("checksums.json", replace.get("checksums.json", raw))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # duplicate names are the point
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as out:
            for name, data in [*body, *checks]:
                kind = zipfile.ZIP_DEFLATED if name in compress else zipfile.ZIP_STORED
                out.writestr(_info(name, kind), data)
    return Path(dst)


def edit_json(data: bytes, fn: Callable[[Any], Any]) -> bytes:
    """Parse JSON bytes, apply ``fn`` (mutating or returning a value) and re-serialise."""
    obj = json.loads(data)
    result = fn(obj)
    return json.dumps(obj if result is None else result, separators=(",", ":")).encode()


def edit_safetensors_header(data: bytes, fn: Callable[[dict[str, Any]], None]) -> bytes:
    """Rewrite a safetensors header (space-padded to 8 bytes), leaving the data bytes alone."""
    size = int.from_bytes(data[:8], "little")
    header = json.loads(data[8 : 8 + size])
    fn(header)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw + data[8 + size :]
