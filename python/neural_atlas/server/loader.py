"""Config and tokenizer loading shared by the estimate endpoint and the job pre-flight.

Both paths go through the one process-wide ``model_files``: a single lock serialises every
load (transformers imports model-specific modules such as gemma3 lazily, and those imports are
not safe to trigger from several threads at once), and the cache, keyed by the resolved model
folder, lets a later estimate or pre-flight reuse an earlier load.
"""

from __future__ import annotations

import threading
from typing import Any

from .models import ResolvedModel


class UnreadableModel(Exception):
    """The model's configuration or tokenizer could not be read (any error while loading)."""


class ModelFiles:
    def __init__(self):
        self._lock = threading.Lock()  # guards the cache and every load
        self._cache: dict[str, tuple[Any, Any]] = {}

    def get(self, resolved: ResolvedModel) -> tuple[Any, Any]:
        """``(config, tokenizer)`` for ``resolved``, loaded at most once.

        Raises ``UnreadableModel`` for anything raised while loading: the tokenizers library
        raises plain ``Exception`` for a corrupt tokenizer.json, so the stage decides, not the type.
        """
        key = str(resolved.path)
        with self._lock:
            cached = self._cache.get(key)
            if cached is None:
                from transformers import AutoConfig, AutoTokenizer

                try:
                    cfg = AutoConfig.from_pretrained(resolved.path, trust_remote_code=False)
                    tok = AutoTokenizer.from_pretrained(resolved.path, trust_remote_code=False)
                except Exception as exc:
                    raise UnreadableModel(str(resolved.path)) from exc
                cached = self._cache[key] = (cfg, tok)
            return cached

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


model_files = ModelFiles()
