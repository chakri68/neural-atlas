"""Saved maps in the lab's out folder: list, read and rename parts.

Clients name a map by its file name only. The name must match ``NAME`` (lower-case letters,
digits, ``.``, ``_``, ``-``, ending ``.map.json``, no leading dot) and the file must be a real
file directly inside the folder: a symlink out of it is refused.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from ..mapping.mapfile import MAX_FILE_BYTES, MapData, MapError, parse_map, set_names

log = logging.getLogger(__name__)

NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,150}\.map\.json$")


class MapNotFound(Exception):
    """No map with this name in the folder (including a name that is not a safe file name)."""


def map_path(out_dir: Path, name: str) -> Path:
    if not NAME.fullmatch(name) or name.endswith(".tmp"):
        raise MapNotFound(name)
    root = Path(out_dir).resolve()
    path = root / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != root:
        raise MapNotFound(name)
    return path


def read_raw(out_dir: Path, name: str) -> tuple[bytes, MapData]:
    """The file's bytes and its fully validated contents. Raises ``MapNotFound``/``MapError``."""
    path = map_path(out_dir, name)
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise MapError("map file is too large")
        raw = path.read_bytes()
    except OSError:
        raise MapNotFound(name) from None
    return raw, parse_map(raw)


def list_maps(out_dir: Path) -> list[dict]:
    """One entry per readable map, by file name. Unreadable or corrupt files are skipped."""
    out = []
    for p in sorted(Path(out_dir).iterdir()):
        if not NAME.fullmatch(p.name):
            continue
        try:
            _, data = read_raw(out_dir, p.name)
        except (MapNotFound, MapError):
            log.warning("skipping a map file that cannot be read: %s", p.name)
            continue
        out.append(
            {
                "file": p.name,
                "model_id": data.model["id"],
                "revision": data.model["revision"],
                "parts": len(data.parts),
                "reviewed": all(part["reviewed"] for part in data.parts),
                "mtime_ns": p.stat().st_mtime_ns,
            }
        )
    return out


def rename_parts(out_dir: Path, name: str, names: dict[int, str], approve_all: bool) -> MapData:
    """``set_names`` on a saved map. Raises ``MapNotFound``/``MapError``; changes nothing on error."""
    path = map_path(out_dir, name)
    return set_names(path, names, approve_all)
