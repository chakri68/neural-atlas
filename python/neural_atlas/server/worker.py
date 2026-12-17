"""Capture worker: runs in one persistent spawned process, one capture at a time.

Protocol (module-internal, shared with ``jobs.py``):

- commands in: ``{"op": "run", "job_id", "path", "model_id", "revision", "dtype", "device",
  "out", "request": {CaptureRequest fields}}`` or ``{"op": "shutdown"}``;
- messages out: ``(job_id, "loaded", {"cached": bool})`` once the model is ready (``cached``
  is True when the previous run's model was reused), ``(job_id, "event", event_dict)`` for
  every capture event, and exactly one
  ``(job_id, "done", outcome)`` per run, where ``outcome`` is ``{"outcome": "complete",
  "n_tokens", "stop_reason"}``, ``{"outcome": "cancelled"}`` or ``{"outcome": "failed",
  "error", "message"}``.

Cancellation is the shared ``stop`` Event, polled before every forward pass; a run also stops
there if the parent process has gone away. The worker ignores SIGINT: Ctrl-C on ``serve``
reaches only the service, whose shutdown cancels the run and reaps this process. Messages carry plain
language only: tracebacks go to this process's stderr, never to the client.
"""

from __future__ import annotations

import errno
import math
import multiprocessing
import os
import queue
import signal
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path

GENERIC_FAILURE = "The capture failed unexpectedly. Details are in the terminal running the lab."
OOM_MESSAGE = (
    "This computer ran out of memory. Try a smaller model or fewer new tokens, "
    "or close other programs."
)
DISK_MESSAGE = "The disk filled up while saving the recording. Free some space and try again."
LOAD_FAILURE = (
    "This model could not be loaded. Its files may be incomplete "
    "or in a format the lab does not support."
)


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    torch = sys.modules.get("torch")
    oom = getattr(torch, "OutOfMemoryError", None) if torch is not None else None
    return oom is not None and isinstance(exc, oom)


def classify(exc: BaseException, *, loading: bool = False) -> tuple[str, str]:
    """Map an exception to a ``(code, plain message)`` pair from the lab's error codes."""
    from ..capture.session import PromptTooLong

    if isinstance(exc, PromptTooLong):
        return "prompt_too_long", (
            f"The prompt is {exc.n} tokens long; the limit is {exc.limit} tokens."
        )
    if _is_oom(exc):
        return "out_of_memory", OOM_MESSAGE
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return "disk_full", DISK_MESSAGE
    if loading:
        return "unsupported_model", LOAD_FAILURE
    return "capture_failed", GENERIC_FAILURE


class _ModelCache:
    """Keeps the most recently loaded model, keyed by (resolved path, dtype, device)."""

    def __init__(self):
        self.key = None
        self.value = None
        self.hit = False

    def get(self, path: str, dtype: str, device: str):
        from ..capture.model_io import load_model

        key = (path, dtype, device)
        self.hit = self.key == key
        if not self.hit:
            self.key = self.value = None  # free the old model before loading the next
            model, tok = load_model(path, None, dtype)
            if device != "cpu":  # hook for cuda/mps; the manager never auto-selects it
                model = model.to(device)
            self.key, self.value = key, (model, tok)
        return self.value


MAX_TEST_DELAY_MS = 5000.0


def _test_token_delay() -> float:
    """Seconds from NEURAL_ATLAS_TEST_TOKEN_DELAY_MS (test-only, off by default).

    Clamped to 0-5000 ms; missing, non-numeric or non-finite values mean no delay.
    """
    try:
        ms = float(os.environ.get("NEURAL_ATLAS_TEST_TOKEN_DELAY_MS", "0"))
    except ValueError:
        return 0.0
    if not math.isfinite(ms):
        return 0.0
    return min(max(ms, 0.0), MAX_TEST_DELAY_MS) / 1000


def _should_stop(stop, parent) -> Callable[[], bool]:
    """Stop a run when cancelled, or when the parent died mid-capture (an orphan never runs on)."""
    if parent is None:
        return stop.is_set
    return lambda: stop.is_set() or not parent.is_alive()


def _run(cmd: dict, evt_q, stop, cache: _ModelCache, parent=None) -> dict:
    from ..capture.session import Cancelled, CaptureRequest, capture_to_file

    job_id = cmd["job_id"]
    if stop.is_set():
        return {"outcome": "cancelled"}
    try:
        model, tok = cache.get(cmd["path"], cmd["dtype"], cmd["device"])
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        traceback.print_exc()
        cache.key = cache.value = None
        code, message = classify(exc, loading=True)
        return {"outcome": "failed", "error": code, "message": message}

    evt_q.put((job_id, "loaded", {"cached": cache.hit}))

    # Test-only: slow each generated token so e2e tests can cancel a run deterministically.
    # Unset (the default) means no delay.
    delay = _test_token_delay()

    def on_event(event: dict) -> None:
        evt_q.put((job_id, "event", event))
        if delay and event.get("type") == "token" and event.get("phase") == "generated":
            time.sleep(delay)

    try:
        result = capture_to_file(
            model,
            tok,
            CaptureRequest(**cmd["request"]),
            out=Path(cmd["out"]),
            model_id=cmd["model_id"],
            revision=cmd["revision"],
            revision_resolved=True,  # the registry pinned it; a local folder has None
            dtype=cmd["dtype"],
            device=cmd["device"],
            on_event=on_event,
            should_stop=_should_stop(stop, parent),
        )
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        traceback.print_exc()
        if _is_oom(exc):
            cache.key = cache.value = None
        code, message = classify(exc)
        return {"outcome": "failed", "error": code, "message": message}
    if isinstance(result, Cancelled):
        return {"outcome": "cancelled"}
    return {
        "outcome": "complete",
        "n_tokens": result.n_tokens,
        "stop_reason": result.stop_reason,
    }


def worker_main(cmd_q, evt_q, stop) -> None:
    """Serve run commands until told to shut down or the parent process goes away."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is the service's to handle
    cache = _ModelCache()
    parent = multiprocessing.parent_process()
    while True:
        try:
            cmd = cmd_q.get(timeout=1.0)
        except queue.Empty:
            if parent is not None and not parent.is_alive():
                return  # never outlive the service
            continue
        except (EOFError, OSError):
            return
        if cmd.get("op") != "run":
            return
        outcome = _run(cmd, evt_q, stop, cache, parent)
        evt_q.put((cmd["job_id"], "done", outcome))
