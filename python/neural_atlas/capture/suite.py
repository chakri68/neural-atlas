"""Prompt suites: load a list of prompts and capture each with one loaded model."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ID_RE = re.compile(r"[a-z0-9-]+")


@dataclass(frozen=True)
class SuitePrompt:
    id: str
    category: str
    prompt: str


def load_suite(path: Path) -> list[SuitePrompt]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError("suite must be a JSON list")
    prompts: list[SuitePrompt] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        try:
            p = SuitePrompt(str(item["id"]), str(item["category"]), str(item["prompt"]))
        except (KeyError, TypeError) as e:
            raise ValueError(f"suite entry {i} needs id, category and prompt") from e
        if not _ID_RE.fullmatch(p.id):
            raise ValueError(f"invalid prompt id {p.id!r}; use [a-z0-9-]+")
        if p.id in seen:
            raise ValueError(f"duplicate prompt id {p.id!r}")
        if not p.prompt.strip():
            raise ValueError(f"prompt {p.id!r} is empty")
        seen.add(p.id)
        prompts.append(p)
    return prompts


def run_suite(
    model: Any,
    tokenizer: Any,
    prompts: list[SuitePrompt],
    out_dir: Path,
    **capture_kwargs: Any,
) -> dict[str, str]:
    """Capture each prompt into ``out_dir/<id>``; returns id -> status."""
    from ..cli import capture_prompt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "suite-summary.json"
    previous: dict[str, dict[str, Any]] = {}
    if summary_path.exists():
        try:
            previous = {p["id"]: p for p in json.loads(summary_path.read_text())["prompts"]}
        except (ValueError, KeyError, TypeError):
            previous = {}

    statuses: dict[str, str] = {}
    entries: list[dict[str, Any]] = []
    for p in prompts:
        target = out_dir / p.id
        entry: dict[str, Any] = {"id": p.id, "category": p.category}
        if target.exists():
            status = "skipped-existing"
            details = {k: v for k, v in previous.get(p.id, {}).items() if k != "status"}
            if "n_tokens" not in details:
                details.update(_details_from_manifest(target))
            entry.update(details)
            print(f"[{p.id}] skipped, {target} already exists")
        else:
            summary = capture_prompt(model, tokenizer, p.prompt, out=target, **capture_kwargs)
            if summary is None:
                status = "skipped-too-long"
            else:
                status = "captured"
                entry.update(
                    n_tokens=summary.n_tokens,
                    n_prompt=summary.n_prompt,
                    stop_reason=summary.stop_reason,
                    answer=summary.answer,
                    capture_s=round(summary.capture_s, 2),
                )
        entry["status"] = status
        statuses[p.id] = status
        entries.append(entry)
        _write_summary(summary_path, entries)

    _write_summary(summary_path, entries)
    return statuses


def _write_summary(path: Path, entries: list[dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"prompts": entries}, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _details_from_manifest(capture_dir: Path) -> dict[str, Any]:
    """Recover summary fields for an existing capture from its manifest and tokens."""
    try:
        manifest = json.loads((capture_dir / "manifest.json").read_text())
        details: dict[str, Any] = {
            "n_tokens": manifest["num_tokens"],
            "stop_reason": manifest["stop_reason"],
            "answer": manifest["generation"]["answer_text"],
        }
        if "capture" in manifest.get("timing_s", {}):
            details["capture_s"] = manifest["timing_s"]["capture"]
        tokens = json.loads((capture_dir / "tokens.json").read_text())
        details["n_prompt"] = sum(1 for t in tokens if t.get("phase") == "prompt")
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return details
