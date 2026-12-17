"""The mapping probe set: a fixed list of short prompts, each with 1-2 topic tags."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

_ID = re.compile(r"[a-z0-9-]+")


@dataclass(frozen=True)
class Probe:
    id: str
    tags: tuple[str, ...]
    prompt: str


def load_probes(path: str | Path) -> list[Probe]:
    """Load and validate a probe file. Raises ``ValueError`` on any malformed entry."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("probe file must be a non-empty list")
    probes: list[Probe] = []
    seen: set[str] = set()
    for i, e in enumerate(data):
        if not isinstance(e, dict):
            raise ValueError(f"probe {i}: not an object")  # noqa: TRY004
        pid, tags, prompt = e.get("id"), e.get("tags"), e.get("prompt")
        if not isinstance(pid, str) or not _ID.fullmatch(pid):
            raise ValueError(f"probe {i}: bad id {pid!r}")
        if pid in seen:
            raise ValueError(f"probe {i}: duplicate id {pid!r}")
        seen.add(pid)
        if (
            not isinstance(tags, list)
            or not tags
            or not all(isinstance(t, str) and t.strip() for t in tags)
        ):
            raise ValueError(f"probe {pid}: tags must be a non-empty list of non-empty strings")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"probe {pid}: empty prompt")
        probes.append(Probe(pid, tuple(tags), prompt))
    return probes


def probe_set_digest(path: str | Path) -> str:
    """sha256 of the probe file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
