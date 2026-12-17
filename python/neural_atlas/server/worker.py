"""Capture worker: runs in one persistent spawned process, one capture at a time.

Protocol (module-internal, shared with ``jobs.py``):

- commands in: ``{"op": "run", "job_id", "path", "model_id", "revision", "dtype", "device",
  "out", "request": {CaptureRequest fields}}``, ``{"op": "map", "job_id", "path", "model_id",
  "revision", "dtype", "device", "out", "run_dir", "probes"}`` (a mapping run: ``out`` is the map
  file, ``run_dir`` the resumable profile folder, ``probes`` the probe file) or
  ``{"op": "shutdown"}``;
- messages out: ``(job_id, "loaded", {"cached": bool})`` once the model is ready (``cached``
  is True when the previous run's model was reused), ``(job_id, "event", event_dict)`` for
  every capture event, and exactly one
  ``(job_id, "done", outcome)`` per run, where ``outcome`` is ``{"outcome": "complete",
  "n_tokens", "stop_reason"}``, ``{"outcome": "cancelled"}`` or ``{"outcome": "failed",
  "error", "message"}``. A map run reports progress as ``progress`` events with a ``stage`` of
  ``probes``, ``clustering`` or ``naming``, and its ``complete`` outcome has no extra fields.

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
MAP_GENERIC_FAILURE = (
    "The mapping failed unexpectedly. Details are in the terminal running the lab."
)
MAP_OOM_MESSAGE = (
    "This computer ran out of memory while mapping. Try a smaller model, or close other programs."
)
MAP_DISK_MESSAGE = "The disk filled up while mapping. Free some space and try again."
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


def classify(
    exc: BaseException, *, loading: bool = False, mapping: bool = False
) -> tuple[str, str]:
    """Map an exception to a ``(code, plain message)`` pair from the lab's error codes."""
    from ..capture.session import PromptTooLong

    if isinstance(exc, PromptTooLong):
        return "prompt_too_long", (
            f"The prompt is {exc.n} tokens long; the limit is {exc.limit} tokens."
        )
    if _is_oom(exc):
        return "out_of_memory", MAP_OOM_MESSAGE if mapping else OOM_MESSAGE
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return "disk_full", MAP_DISK_MESSAGE if mapping else DISK_MESSAGE
    if loading:
        return "unsupported_model", LOAD_FAILURE
    if mapping:
        return "map_failed", MAP_GENERIC_FAILURE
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


def _load(cmd: dict, evt_q, cache: _ModelCache):
    """The run's model and tokenizer, or a ``failed`` outcome dict if loading failed."""
    try:
        loaded = cache.get(cmd["path"], cmd["dtype"], cmd["device"])
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        traceback.print_exc()
        cache.key = cache.value = None
        code, message = classify(exc, loading=True)
        return {"outcome": "failed", "error": code, "message": message}
    evt_q.put((cmd["job_id"], "loaded", {"cached": cache.hit}))
    return loaded


def _run_map(cmd: dict, evt_q, stop, cache: _ModelCache, parent=None) -> dict:
    from ..mapping.probes import load_probes, probe_set_digest
    from ..mapping.run import run_map

    job_id = cmd["job_id"]
    if stop.is_set():
        return {"outcome": "cancelled"}
    loaded = _load(cmd, evt_q, cache)
    if isinstance(loaded, dict):
        return loaded
    model, tok = loaded
    evt_q.put((job_id, "event", {"type": "phase", "state": "mapping"}))
    delay = _test_token_delay()  # test-only, as for captures: slow each probe

    def on_progress(done: int, total: int) -> None:
        evt_q.put(
            (job_id, "event", {"type": "progress", "stage": "probes", "done": done, "total": total})
        )
        if delay and done < total:
            time.sleep(delay)

    def on_stage(name: str, k: int | None) -> None:
        event = {"type": "progress", "stage": name}
        if name == "clustering":
            event["k"] = k
        evt_q.put((job_id, "event", event))

    probes_path = Path(cmd["probes"])
    try:
        probes = load_probes(probes_path)
        result = run_map(
            model,
            tok,
            probes,
            model_id=cmd["model_id"],
            revision=cmd["revision"],
            dtype=cmd["dtype"],
            probe_set_id=probes_path.name.removesuffix(".json"),
            probe_sha256=probe_set_digest(probes_path),
            run_dir=Path(cmd["run_dir"]),
            out=Path(cmd["out"]),
            on_progress=on_progress,
            on_stage=on_stage,
            should_stop=_should_stop(stop, parent),
        )
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        traceback.print_exc()
        if _is_oom(exc):
            cache.key = cache.value = None
        code, message = classify(exc, mapping=True)
        return {"outcome": "failed", "error": code, "message": message}
    if result is None:
        return {"outcome": "cancelled"}
    return {"outcome": "complete"}


def _run(cmd: dict, evt_q, stop, cache: _ModelCache, parent=None) -> dict:
    from ..capture.session import Cancelled, CaptureRequest, capture_to_file

    job_id = cmd["job_id"]
    if stop.is_set():
        return {"outcome": "cancelled"}
    loaded = _load(cmd, evt_q, cache)
    if isinstance(loaded, dict):
        return loaded
    model, tok = loaded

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
        op = cmd.get("op")
        if op == "run":
            outcome = _run(cmd, evt_q, stop, cache, parent)
        elif op == "map":
            outcome = _run_map(cmd, evt_q, stop, cache, parent)
        else:
            return
        evt_q.put((cmd["job_id"], "done", outcome))
