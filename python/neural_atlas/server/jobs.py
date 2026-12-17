"""Single-job capture runner for the local lab.

One job is active at a time. Each job gets a driver thread that runs the pre-flight checks
(estimate, prompt length, free disk) in this process, then hands the capture to one persistent
spawned worker process (``worker.py``) and pumps its events into the job's event log. Event
sequence numbers start at 1 and increase by 1 per job, ready for SSE ``id:`` / ``Last-Event-ID``.

A job's log always ends with a terminal event: ``complete`` on success, or ``error`` followed by
``phase {state: failed}``, or ``phase {state: cancelled}``. Consumers should stop once the job's
state is in ``TERMINAL`` and they have read every event.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import multiprocessing
import os
import queue
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..capture.session import CaptureRequest
from ..mapping.mapfile import model_slug
from ..natlas.writer import TEMP_PREFIX, remove_stale_temps
from .loader import UnreadableModel, model_files
from .models import ModelNotUsable, ModelRegistry, ResolvedModel
from .worker import worker_main

log = logging.getLogger(__name__)

TERMINAL = frozenset({"complete", "cancelled", "failed"})
# Peak disk use of one capture: the chunk folder (the tensor bytes) still exists while
# write_natlas streams a second copy of them into the archive temp file, so the peak is about
# twice the tensor bytes. The slack covers tokens.json, stats.json, the manifest and the zip
# overhead, which the tensor estimate leaves out.
DISK_SLACK_BYTES = 64 * 1024 * 1024
CANCEL_GRACE_S = 10.0
MAX_NEW_TOKENS = 128
MAX_PROMPT_TOKENS = 256
PROFILES = ("standard", "detailed")
_POLL_S = 0.1
MAP_RUNS_DIR = ".natlas-map-runs"  # resumable profile folders, one per model slug; never swept
MAP_SUFFIX = ".map.json"
DEFAULT_PROBES = Path(__file__).resolve().parents[2] / "probes" / "mapping-v1.json"
PROBES_ENV = "NEURAL_ATLAS_MAP_PROBES"  # test hook: use another probe file

DEAD_WORKER_MESSAGE = (
    "The capture process stopped unexpectedly. The computer may have run out of memory; "
    "try a smaller model or fewer new tokens."
)
INTERNAL_MESSAGE = "The capture failed unexpectedly. Details are in the terminal running the lab."
DEAD_MAP_WORKER_MESSAGE = (
    "The mapping process stopped unexpectedly. The computer may have run out of memory; "
    "try a smaller model."
)
INTERNAL_MAP_MESSAGE = (
    "The mapping failed unexpectedly. Details are in the terminal running the lab."
)


class Busy(Exception):
    """Another job is still active."""


class JobNotFound(KeyError):
    """No job with this id."""


class JobNotComplete(Exception):
    """The job has no finished recording (it is still running, failed or was cancelled)."""


@dataclass(frozen=True)
class Event:
    seq: int
    type: str
    data: dict[str, Any]


@dataclass
class Job:
    id: str
    model_id: str
    request: CaptureRequest | None = None  # None for a map job
    kind: str = "capture"  # "capture" or "map"
    state: str = "queued"
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    file: str | None = None  # basename under out_dir, set when complete
    error: dict[str, str] | None = None  # {"error": code, "message": plain text}
    events: list[Event] = field(default_factory=list)
    model_cached: bool | None = None  # True when the worker reused an already-loaded model
    # driver-private state
    _out: Path | None = field(default=None, repr=False)
    _run_dir: Path | None = field(default=None, repr=False)  # map jobs: resumable profiles
    _cancel_requested: bool = field(default=False, repr=False)
    _cancel_deadline: float | None = field(default=None, repr=False)
    _worker: _Worker | None = field(default=None, repr=False)


@dataclass
class _Worker:
    process: Any
    cmd_q: Any
    evt_q: Any
    stop: Any


def spawn_worker(ctx, cmd_q, evt_q, stop, *, target: Callable = worker_main):
    """Default worker factory: an unstarted daemon process running ``target``."""
    return ctx.Process(
        target=target, args=(cmd_q, evt_q, stop), name="neural-atlas-worker", daemon=True
    )


def _slug(prompt: str) -> str:
    words = " ".join(prompt.split()[:6]).lower()
    slug = re.sub(r"[^a-z0-9]+", "-", words).strip("-")[:40].strip("-")
    return slug or "recording"


def recording_name(out_dir: Path, prompt: str, now: datetime) -> str:
    """``{YYYYMMDD-HHMMSS}-{slug}.natlas``, suffixed ``-2``, ``-3``… if the name is taken."""
    base = f"{now:%Y%m%d-%H%M%S}-{_slug(prompt)}"
    name, n = f"{base}.natlas", 1
    while (Path(out_dir) / name).exists():
        n += 1
        name = f"{base}-{n}.natlas"
    return name


def _int_in(value: Any, low: int, high: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def validate_request(req: CaptureRequest) -> None:
    """Raise ``ValueError`` with a plain message if ``req`` is outside the lab's limits."""
    if not _int_in(req.max_new_tokens, 1, MAX_NEW_TOKENS):
        raise ValueError(f"New tokens must be a whole number from 1 to {MAX_NEW_TOKENS}.")
    if not _int_in(req.max_prompt_tokens, 1, MAX_PROMPT_TOKENS):
        raise ValueError(
            f"The prompt token limit must be a whole number from 1 to {MAX_PROMPT_TOKENS}."
        )
    if req.profile not in PROFILES:
        raise ValueError("The profile must be standard or detailed.")
    if not isinstance(req.prompt, str) or not req.prompt.strip():
        raise ValueError("The prompt is empty.")


def map_name(out_dir: Path, slug: str) -> str:
    """``{slug}.map.json``, suffixed ``-2``, ``-3``… if taken, so a reviewed map is never lost."""
    name, n = f"{slug}{MAP_SUFFIX}", 1
    while (Path(out_dir) / name).exists():
        n += 1
        name = f"{slug}-{n}{MAP_SUFFIX}"
    return name


def disk_needed(total_bytes: int) -> int:
    """Free bytes a capture needs: chunk folder + archive copy + slack (see DISK_SLACK_BYTES)."""
    return 2 * total_bytes + DISK_SLACK_BYTES


def _mb(n: float) -> str:
    return f"{n / 1e6:,.1f} MB"


class JobManager:
    def __init__(
        self,
        registry: ModelRegistry,
        out_dir: Path,
        *,
        worker_factory: Callable = spawn_worker,
        dtype: str = "float32",
        device: str = "cpu",
        cancel_grace: float = CANCEL_GRACE_S,
        probes_path: Path | None = None,
    ):
        self.registry = registry
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._sweep_stale_temps()
        self.dtype = dtype
        self.device = device
        self.cancel_grace = cancel_grace
        self.probes_path = Path(probes_path or os.environ.get(PROBES_ENV) or DEFAULT_PROBES)
        self._factory = worker_factory
        self._ctx = multiprocessing.get_context("spawn")
        self._worker: _Worker | None = None
        self._worker_lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._active: Job | None = None
        self._threads: list[threading.Thread] = []
        # One threading.Condition guards every job and its event log. The producer is a plain
        # thread pumping a multiprocessing queue, and consumers may live on any event loop (or
        # none), so a loop-agnostic lock is simpler than bridging an asyncio.Condition to one
        # particular loop; async callers wait on it via asyncio.to_thread (see wait_events).
        self._cond = threading.Condition()
        self._closed = False

    # -- public API -------------------------------------------------------------------------------

    def start(self, model_id: str, req: CaptureRequest) -> Job:
        """Queue a capture. Raises ``UnknownModel`` for an unlisted id and ``Busy`` if a job is
        active, and ``ValueError`` for a request outside the limits. An unusable model gives a
        job that has already failed (``unsupported_model``)."""
        validate_request(req)
        return self._begin(model_id, "capture", req, self._drive)

    def start_map(self, model_id: str) -> Job:
        """Queue a mapping run. Shares the one-job-at-a-time rule with captures; the errors
        are those of ``start``."""
        return self._begin(model_id, "map", None, self._drive_map)

    def _begin(
        self,
        model_id: str,
        kind: str,
        req: CaptureRequest | None,
        driver: Callable[[Job, ResolvedModel], None],
    ) -> Job:
        try:
            resolved: ResolvedModel | None = self.registry.resolve(model_id)
            not_usable = None
        except ModelNotUsable as exc:
            resolved, not_usable = None, exc.reason
        with self._cond:
            if self._closed:
                raise RuntimeError("the job manager has shut down")
            if self._active is not None and self._active.state not in TERMINAL:
                raise Busy()
            job = Job(id=uuid.uuid4().hex, model_id=model_id, request=req, kind=kind)
            self._jobs[job.id] = job
            self._emit(job, "phase", {"state": "queued"})
            if resolved is None:
                self._fail(job, "unsupported_model", not_usable)
                return job
            self._active = job
        thread = threading.Thread(
            target=driver, args=(job, resolved), name=f"job-{job.id[:8]}", daemon=True
        )
        self._threads = [t for t in self._threads if t.is_alive()] + [thread]
        thread.start()
        return job

    def map_estimate(self, model_id: str) -> dict[str, float | int]:
        """``{"seconds", "bytes"}`` for mapping ``model_id`` with the lab's probe set, from the
        config and file sizes only. Raises ``UnknownModel``, ``ModelNotUsable``,
        ``UnreadableModel`` or ``ValueError`` (an odd config or probe file)."""
        from ..capture.session import config_layer_widths
        from ..mapping.probes import load_probes
        from ..mapping.run import estimate_map

        resolved = self.registry.resolve(model_id)
        cfg, _ = model_files.get(resolved)
        widths = config_layer_widths(cfg)
        n_probes = len(load_probes(self.probes_path))
        size = next((e.size_bytes for e in self.registry.list() if e.id == model_id), 0)
        return estimate_map(widths, n_probes, size)

    def get(self, id: str) -> Job:
        with self._cond:
            try:
                return self._jobs[id]
            except KeyError:
                raise JobNotFound(id) from None

    def cancel(self, id: str) -> None:
        """Ask a job to stop. A worker that ignores the request is killed after the grace."""
        with self._cond:
            job = self.get(id)
            if job.state in TERMINAL or job._cancel_requested:
                return
            job._cancel_requested = True
            job._cancel_deadline = time.monotonic() + self.cancel_grace
            if job._worker is not None:
                job._worker.stop.set()
            self._cond.notify_all()

    def events_after(self, id: str, seq: int) -> list[Event]:
        with self._cond:
            return list(self.get(id).events[max(seq, 0) :])

    async def wait_events(self, id: str, seq: int, timeout: float) -> list[Event]:
        """Events after ``seq`` as soon as any exist; ``[]`` at the timeout, or at once if the
        job is terminal and fully read. The wait runs in a worker thread (see ``_cond``)."""
        self.get(id)
        return await asyncio.to_thread(self._wait_blocking, id, seq, timeout)

    def snapshot_path(self, id: str) -> Path:
        with self._cond:
            job = self.get(id)
            if job.kind != "capture" or job.state != "complete" or job.file is None:
                raise JobNotComplete(id)
            return self.out_dir / job.file

    def shutdown(self) -> None:
        """Stop any active job, terminate the worker and reap it. Safe to call twice."""
        with self._cond:
            self._closed = True
            active = self._active
            if active is not None and active.state not in TERMINAL:
                active._cancel_requested = True
                active._cancel_deadline = time.monotonic()  # no grace on shutdown
                if active._worker is not None:
                    active._worker.stop.set()
            self._cond.notify_all()
        for t in self._threads:
            t.join(timeout=self.cancel_grace + 5)
        with self._worker_lock:
            worker, self._worker = self._worker, None
        if worker is not None:
            try:
                worker.cmd_q.put({"op": "shutdown"})
            except (OSError, ValueError):
                pass
            worker.process.join(timeout=5)
            self._discard(worker)

    def _sweep_stale_temps(self) -> None:
        """Remove temp files and chunk folders that captures killed in earlier runs left behind,
        and half-written map temp files. Only the writers' temp names are touched, never a
        finished ``.natlas`` or ``.map.json`` and never the resumable map run folders."""
        for p in self.out_dir.iterdir():
            if not (p.name.startswith(TEMP_PREFIX) or p.name.endswith(MAP_SUFFIX + ".tmp")):
                continue
            try:
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p)
                else:
                    p.unlink(missing_ok=True)
            except OSError as exc:
                log.warning("could not remove a stale temporary capture file: %s", exc)

    # -- event log ---------------------------------------------------------------------------------

    def _emit(self, job: Job, type: str, data: dict[str, Any]) -> None:
        with self._cond:
            job.events.append(Event(len(job.events) + 1, type, data))
            if type == "phase":
                job.state = data["state"]
            self._cond.notify_all()

    def _wait_blocking(self, id: str, seq: int, timeout: float) -> list[Event]:
        with self._cond:
            job = self.get(id)
            self._cond.wait_for(
                lambda: len(job.events) > seq or job.state in TERMINAL or self._closed,
                timeout=timeout,
            )
            return list(job.events[max(seq, 0) :])

    # Every terminal transition goes through these three methods, each guarded under the lock,
    # so a job never gets more than one terminal event.

    def _fail(self, job: Job, code: str, message: str) -> None:
        with self._cond:
            if job.state in TERMINAL:
                return
            job.error = {"error": code, "message": message}
            self._emit(job, "error", dict(job.error))
            self._emit(job, "phase", {"state": "failed"})

    def _cancelled(self, job: Job) -> None:
        with self._cond:
            if job.state not in TERMINAL:
                self._emit(job, "phase", {"state": "cancelled"})

    def _complete(self, job: Job, data: dict[str, Any]) -> None:
        with self._cond:
            if job.state in TERMINAL:
                return
            job.file = data["file"] if "file" in data else data["map"]
            job.state = "complete"
            self._emit(job, "complete", data)

    # -- driver --------------------------------------------------------------------------------------

    def _drive_map(self, job: Job, resolved: ResolvedModel) -> None:
        try:
            if not self._preflight_map(job, resolved):
                return
            slug = model_slug(resolved.model_id_for_metadata)[:100].strip("-.") or "model"
            out = self.out_dir / map_name(self.out_dir, slug)
            job._out = out
            job._run_dir = self.out_dir / MAP_RUNS_DIR / slug
            worker = self._ensure_worker()
            with self._cond:
                if job._cancel_requested:
                    self._cancelled(job)
                    return
                worker.stop.clear()
                job._worker = worker
                self._emit(job, "phase", {"state": "loading"})
            worker.cmd_q.put(
                {
                    "op": "map",
                    "job_id": job.id,
                    "path": str(resolved.path),
                    "model_id": resolved.model_id_for_metadata,
                    "revision": resolved.revision,
                    "dtype": self.dtype,
                    "device": self.device,
                    "out": str(out),
                    "run_dir": str(job._run_dir),
                    "probes": str(self.probes_path),
                }
            )
            self._pump(job, worker)
        except BaseException as exc:
            log.exception("job %s failed in the runner", job.id)
            try:
                if job._worker is not None:
                    self._replace(job._worker)
                self._cleanup(job)
            finally:
                self._fail(job, "map_failed", INTERNAL_MAP_MESSAGE)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise

    def _preflight_map(self, job: Job, resolved: ResolvedModel) -> bool:
        """Same stages as ``_preflight``: files -> ``unsupported_model``, a ``ValueError`` from
        the estimate or the probe file -> ``bad_request``, then the free-disk check."""
        from ..capture.session import config_layer_widths
        from ..mapping.probes import load_probes
        from ..mapping.run import estimate_map

        try:
            cfg, _ = model_files.get(resolved)
        except UnreadableModel:
            log.warning("could not read a model's config or tokenizer", exc_info=True)
            self._fail(
                job,
                "unsupported_model",
                "This model's configuration or tokenizer could not be read.",
            )
            return False
        try:
            widths = config_layer_widths(cfg)
            n_probes = len(load_probes(self.probes_path))
        except (ValueError, OSError) as exc:
            log.warning("map pre-flight rejected the request: %s", exc)
            self._fail(
                job, "bad_request", "The mapping probe set or the model's layout is not usable."
            )
            return False
        need = estimate_map(widths, n_probes, 0)["bytes"]
        free = shutil.disk_usage(self.out_dir).free
        if need > free:
            self._fail(
                job,
                "disk_full",
                f"Not enough free disk space: mapping needs up to {_mb(need)} "
                f"but only {_mb(free)} is free.",
            )
            return False
        with self._cond:
            if job._cancel_requested:
                self._cancelled(job)
                return False
        return True

    def _drive(self, job: Job, resolved: ResolvedModel) -> None:
        try:
            if not self._preflight(job, resolved):
                return
            out = self.out_dir / recording_name(self.out_dir, job.request.prompt, datetime.now())
            job._out = out
            worker = self._ensure_worker()
            with self._cond:
                if job._cancel_requested:
                    self._cancelled(job)
                    return
                worker.stop.clear()
                job._worker = worker
                self._emit(job, "phase", {"state": "loading"})
            worker.cmd_q.put(
                {
                    "op": "run",
                    "job_id": job.id,
                    "path": str(resolved.path),
                    "model_id": resolved.model_id_for_metadata,
                    "revision": resolved.revision,
                    "dtype": self.dtype,
                    "device": self.device,
                    "out": str(out),
                    "request": asdict(job.request),
                }
            )
            self._pump(job, worker)
        except BaseException as exc:
            # Whatever happens, the job ends terminal so the manager is never stuck busy.
            log.exception("job %s failed in the runner", job.id)
            try:
                if job._worker is not None:  # it may still be capturing: never leave it running
                    self._replace(job._worker)
                self._cleanup(job)
            finally:
                self._fail(job, "capture_failed", INTERNAL_MESSAGE)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise

    def _preflight(self, job: Job, resolved: ResolvedModel) -> bool:
        """Estimate from config + tokenizer only, then check prompt length and free disk.

        Errors split by stage, as in the estimate endpoint: reading the files ->
        ``unsupported_model``; a ``ValueError`` from the estimate -> ``bad_request``; anything
        else propagates to ``_drive``, which logs it and fails the job ``capture_failed``.
        """
        from ..capture.session import estimate

        req = job.request
        try:
            cfg, tok = model_files.get(resolved)
        except UnreadableModel:
            log.warning("could not read a model's config or tokenizer", exc_info=True)
            self._fail(
                job,
                "unsupported_model",
                "This model's configuration or tokenizer could not be read.",
            )
            return False
        try:
            est = estimate(cfg, tok, req)
        except ValueError as exc:
            self._fail(job, "bad_request", str(exc))
            return False
        if est.prompt_tokens > req.max_prompt_tokens:
            self._fail(
                job,
                "prompt_too_long",
                f"The prompt is {est.prompt_tokens} tokens long; "
                f"the limit is {req.max_prompt_tokens} tokens.",
            )
            return False
        need = disk_needed(est.total_bytes)
        free = shutil.disk_usage(self.out_dir).free
        if need > free:
            self._fail(
                job,
                "disk_full",
                f"Not enough free disk space: this recording needs up to {_mb(need)} "
                f"but only {_mb(free)} is free.",
            )
            return False
        with self._cond:
            if job._cancel_requested:
                self._cancelled(job)
                return False
        return True

    def _pump(self, job: Job, worker: _Worker) -> None:
        while True:
            msg = self._next_message(worker)
            if msg is not None and self._handle(job, msg):
                return
            # Checked on every iteration: a worker that ignores cancel may still be chatty.
            deadline = job._cancel_deadline
            if deadline is not None and time.monotonic() >= deadline:
                log.warning("worker ignored cancel for %.1fs; killing it", self.cancel_grace)
                self._replace(worker)
                self._cleanup(job)
                self._cancelled(job)
                return
            if not worker.process.is_alive():
                # Messages put just before exit may still be in the pipe: drain them first.
                while (msg := self._next_message(worker)) is not None:
                    if self._handle(job, msg):
                        return
                self._replace(worker)
                self._cleanup(job)
                if job._cancel_requested:
                    self._cancelled(job)
                else:
                    log.error("worker exited with code %s", worker.process.exitcode)
                    if job.kind == "map":
                        self._fail(job, "map_failed", DEAD_MAP_WORKER_MESSAGE)
                    else:
                        self._fail(job, "capture_failed", DEAD_WORKER_MESSAGE)
                return

    def _handle(self, job: Job, msg) -> bool:
        """Apply one worker message to ``job``; True once the run is over."""
        job_id, kind, payload = msg
        if job_id != job.id:
            return False
        if kind == "event":
            self._relay(job, payload)
        elif kind == "loaded":
            job.model_cached = bool(payload["cached"])
        elif kind == "done":
            self._finish(job, payload)
            return True
        return False

    def _relay(self, job: Job, event: dict[str, Any]) -> None:
        self._emit(job, event["type"], {k: v for k, v in event.items() if k != "type"})

    @staticmethod
    def _next_message(worker: _Worker):
        try:
            return worker.evt_q.get(timeout=_POLL_S)
        except queue.Empty:
            return None
        except (EOFError, OSError, ValueError):
            return None

    def _finish(self, job: Job, outcome: dict[str, Any]) -> None:
        kind = outcome["outcome"]
        if kind == "complete" and job.kind == "map":
            out = job._out
            if out is None or not out.is_file():
                log.error("worker reported a map that was not written")
                self._cleanup(job)
                self._fail(job, "map_failed", INTERNAL_MAP_MESSAGE)
                return
            self._complete(job, {"map": out.name})
            if job._run_dir is not None:  # the map is saved: the profiles (large) are not needed
                shutil.rmtree(job._run_dir, ignore_errors=True)
            return
        if kind == "complete":
            out = job._out
            try:  # everything that can fail, before the terminal transition
                data = {
                    "file": out.name,
                    "size_bytes": out.stat().st_size,
                    "n_tokens": int(outcome["n_tokens"]),
                    "stop_reason": str(outcome["stop_reason"]),
                }
            except (OSError, KeyError, TypeError, ValueError):
                log.exception("worker reported a recording that cannot be read")
                self._cleanup(job)
                self._fail(job, "capture_failed", INTERNAL_MESSAGE)
                return
            self._complete(job, data)
            return
        self._cleanup(job)
        if kind == "cancelled":
            self._cancelled(job)
        else:
            self._fail(job, outcome["error"], outcome["message"])

    def _cleanup(self, job: Job) -> None:
        """Remove temp files and chunk folders a stopped or killed capture left behind."""
        if job._out is None:
            return
        if job.kind == "map":  # the name was reserved for this job, so nothing of value is lost
            for p in (job._out, job._out.with_name(job._out.name + ".tmp")):
                try:
                    p.unlink(missing_ok=True)
                except OSError as exc:
                    log.warning("could not remove temporary map files: %s", exc)
            return
        try:
            remove_stale_temps(job._out)
        except OSError as exc:
            if exc.errno != errno.ENOENT:
                log.warning("could not remove temporary capture files: %s", exc)

    # -- worker process ------------------------------------------------------------------------------

    def _ensure_worker(self) -> _Worker:
        with self._worker_lock:
            if self._worker is not None and self._worker.process.is_alive():
                return self._worker
            if self._worker is not None:
                self._discard(self._worker)
            ctx = self._ctx
            cmd_q, evt_q, stop = ctx.Queue(), ctx.Queue(), ctx.Event()
            process = self._factory(ctx, cmd_q, evt_q, stop)
            process.start()
            self._worker = _Worker(process, cmd_q, evt_q, stop)
            return self._worker

    def _replace(self, worker: _Worker) -> None:
        """Kill ``worker``; the next job spawns a fresh one with fresh queues."""
        with self._worker_lock:
            if self._worker is worker:
                self._worker = None
        self._discard(worker)

    @staticmethod
    def _discard(worker: _Worker) -> None:
        proc = worker.process
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2)
        if proc.is_alive():
            proc.kill()
        proc.join(timeout=5)
        for q in (worker.cmd_q, worker.evt_q):
            q.cancel_join_thread()  # never block exit on a dead reader
            q.close()
