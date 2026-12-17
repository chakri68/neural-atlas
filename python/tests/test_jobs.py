import asyncio
import json
import os
import shutil
import signal
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_atlas.capture.session import CaptureRequest
from neural_atlas.natlas.testing import save_tiny_model
from neural_atlas.server.jobs import (
    TERMINAL,
    Busy,
    JobManager,
    JobNotComplete,
    recording_name,
    spawn_worker,
)
from neural_atlas.server.models import ModelRegistry, UnknownModel
from neural_atlas.server.worker import worker_main

PROMPT = "what is the capital of india"

# -- worker targets (top level so the spawn child can import them) --------------------------------


def slow_worker(cmd_q, evt_q, stop):
    """The real worker, with a short sleep per generated token so tests can cancel mid-decode."""
    import neural_atlas.capture.generate as gen

    real = gen.run_capture

    def slowed(*args, on_token=None, **kwargs):
        def tick(*t):
            time.sleep(0.02)
            on_token(*t)

        return real(*args, on_token=tick, **kwargs)

    gen.run_capture = slowed
    worker_main(cmd_q, evt_q, stop)


def hang_worker(cmd_q, evt_q, stop):
    """Accepts one run, reports prefill, then ignores cancellation forever."""
    cmd = cmd_q.get()
    evt_q.put((cmd["job_id"], "event", {"type": "phase", "state": "prefill"}))
    while True:
        time.sleep(1)


def crash_worker(cmd_q, evt_q, stop):
    """Dies the way an OOM-killed process does."""
    cmd_q.get()
    os.kill(os.getpid(), signal.SIGKILL)


def chatty_worker(cmd_q, evt_q, stop):
    """Ignores cancellation but keeps emitting a token every 50 ms, with partial files on disk."""
    cmd = cmd_q.get()
    out = Path(cmd["out"])
    (out.parent / f".natlas-tmp-{out.name}.partial").write_bytes(b"x")
    (out.parent / f".natlas-tmp-{out.name}.chunks.abc").mkdir()
    evt_q.put((cmd["job_id"], "event", {"type": "phase", "state": "prefill"}))
    i = 0
    while True:
        tok = {"type": "token", "position": i, "piece": "a", "token_id": 5, "phase": "generated"}
        evt_q.put((cmd["job_id"], "event", tok))
        i += 1
        time.sleep(0.05)


def lying_worker(cmd_q, evt_q, stop):
    """Reports success without writing the recording."""
    while True:
        cmd = cmd_q.get()
        if cmd.get("op") != "run":
            return
        done = {"outcome": "complete", "n_tokens": 3, "stop_reason": "max_new_tokens"}
        evt_q.put((cmd["job_id"], "done", done))


class Factory:
    """Hands out workers running ``targets`` in order, then the slow real worker."""

    def __init__(self, *targets):
        self.targets = list(targets)
        self.calls = 0

    def __call__(self, ctx, cmd_q, evt_q, stop):
        self.calls += 1
        target = self.targets.pop(0) if self.targets else slow_worker
        return spawn_worker(ctx, cmd_q, evt_q, stop, target=target)


# -- fixtures -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    tiny = save_tiny_model(root / "tiny")
    mix = root / "mixtral"
    shutil.copytree(tiny, mix)
    cfg = json.loads((mix / "config.json").read_text())
    cfg["model_type"] = "mixtral"
    (mix / "config.json").write_text(json.dumps(cfg))
    return ModelRegistry([root], hf_cache=tmp_path_factory.mktemp("hub"))


def model_id(registry, label):
    return next(e.id for e in registry.list() if e.label == label)


@pytest.fixture(scope="module")
def manager(registry, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    mgr = JobManager(registry, out, worker_factory=Factory())
    yield mgr
    mgr.shutdown()


def wait_done(mgr, job_id, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = mgr.get(job_id)
        if job.state in TERMINAL:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job still {mgr.get(job_id).state}")


def wait_for(predicate, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition not reached")


def leftovers(out_dir: Path):
    return sorted(
        p.name
        for p in out_dir.iterdir()
        if p.name.startswith(".natlas-tmp-") or "chunks." in p.name or p.suffix == ".natlas"
    )


def terminal_count(job):
    return sum(
        1
        for e in job.events
        if e.type in ("complete", "error")
        or (e.type == "phase" and e.data["state"] in ("cancelled", "failed"))
    ) - sum(1 for e in job.events if e.type == "error")  # error + phase failed count once


def phases(job):
    return [e.data["state"] for e in job.events if e.type == "phase"]


# -- pure helpers ---------------------------------------------------------------------------------


def test_recording_name_slug_and_collisions(tmp_path):
    now = datetime(2026, 12, 17, 9, 5, 7)
    assert (
        recording_name(tmp_path, PROMPT, now)
        == "20261217-090507-what-is-the-capital-of-india.natlas"
    )
    (tmp_path / "20261217-090507-what-is-the-capital-of-india.natlas").touch()
    assert recording_name(tmp_path, PROMPT, now).endswith("-india-2.natlas")
    (tmp_path / "20261217-090507-what-is-the-capital-of-india-2.natlas").touch()
    assert recording_name(tmp_path, PROMPT, now).endswith("-india-3.natlas")
    hostile = recording_name(tmp_path, "../../etc/PASSWD Ünïcode!! " + "x" * 80, now)
    slug = hostile.removeprefix("20261217-090507-").removesuffix(".natlas")
    assert set(slug) <= set("abcdefghijklmnopqrstuvwxyz0123456789-")
    assert 0 < len(slug) <= 40 and not slug.startswith("-") and not slug.endswith("-")
    assert recording_name(tmp_path, "   ", now) == "20261217-090507-recording.natlas"


@pytest.mark.parametrize(
    "req",
    [
        CaptureRequest(PROMPT, max_new_tokens=0),
        CaptureRequest(PROMPT, max_new_tokens=129),
        CaptureRequest(PROMPT, max_prompt_tokens=0),
        CaptureRequest(PROMPT, max_prompt_tokens=257),
        CaptureRequest(PROMPT, profile="compact"),
    ],
)
def test_start_rejects_out_of_range_requests(registry, tmp_path, req):
    factory = Factory()
    mgr = JobManager(registry, tmp_path, worker_factory=factory)
    with pytest.raises(ValueError) as info:
        mgr.start(model_id(registry, "tiny"), req)
    assert str(info.value) and "/" not in str(info.value)
    assert mgr._jobs == {} and mgr._active is None and factory.calls == 0
    mgr.shutdown()


def test_start_accepts_limits(registry, tmp_path, monkeypatch):
    mgr = JobManager(registry, tmp_path, worker_factory=Factory())
    monkeypatch.setattr(mgr, "_drive", lambda job, resolved: None)
    for req in (
        CaptureRequest(PROMPT, max_new_tokens=1, max_prompt_tokens=1),
        CaptureRequest(PROMPT, max_new_tokens=128, max_prompt_tokens=256, profile="detailed"),
    ):
        job = mgr.start(model_id(registry, "tiny"), req)
        mgr._active = None  # nothing runs: free the slot for the next start
        assert job.state == "queued"
    mgr.shutdown()


class Boom(BaseException):
    pass


# SystemExit is re-raised after the job is failed, so the thread reports it: expected here.
@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("exc", [Boom, SystemExit])
def test_runner_crash_ends_job_and_frees_manager(registry, tmp_path, monkeypatch, exc):
    mgr = JobManager(registry, tmp_path, worker_factory=Factory())

    def boom(job, resolved):
        raise exc()

    monkeypatch.setattr(mgr, "_preflight", boom)
    job = wait_done(mgr, mgr.start(model_id(registry, "tiny"), CaptureRequest(PROMPT)).id)
    assert job.state == "failed" and job.error["error"] == "capture_failed"
    assert terminal_count(job) == 1
    monkeypatch.setattr(mgr, "_preflight", lambda job, resolved: False)
    mgr.start(model_id(registry, "tiny"), CaptureRequest(PROMPT))  # not Busy
    mgr.shutdown()


def test_single_terminal_event_even_if_failed_twice(registry, tmp_path):
    mgr = JobManager(registry, tmp_path, worker_factory=Factory())
    job = mgr.start(model_id(registry, "mixtral"), CaptureRequest(PROMPT))
    mgr._fail(job, "capture_failed", "again")
    mgr._cancelled(job)
    assert terminal_count(job) == 1 and job.error["error"] == "unsupported_model"
    mgr.shutdown()


# -- failures that never reach the worker -----------------------------------------------------------


def test_unknown_model_raises(registry, tmp_path):
    mgr = JobManager(registry, tmp_path, worker_factory=Factory())
    with pytest.raises(UnknownModel):
        mgr.start("local:000000000000", CaptureRequest(PROMPT))
    mgr.shutdown()


def test_unsupported_model_fails_job(registry, tmp_path):
    factory = Factory()
    mgr = JobManager(registry, tmp_path, worker_factory=factory)
    job = wait_done(mgr, mgr.start(model_id(registry, "mixtral"), CaptureRequest(PROMPT)).id)
    assert job.state == "failed"
    assert job.error["error"] == "unsupported_model"
    assert job.events[-2].type == "error" and job.events[-2].data == job.error
    assert phases(job)[-1] == "failed"
    assert factory.calls == 0
    mgr.shutdown()


def test_disk_check_fails_before_loading(registry, tmp_path, monkeypatch):
    factory = Factory()
    mgr = JobManager(registry, tmp_path, worker_factory=factory)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=10**9, free=100))
    job = wait_done(mgr, mgr.start(model_id(registry, "tiny"), CaptureRequest(PROMPT)).id)
    assert job.state == "failed" and job.error["error"] == "disk_full"
    assert "loading" not in phases(job)
    assert factory.calls == 0
    assert leftovers(tmp_path) == []
    mgr.shutdown()


def test_prompt_too_long_fails_before_loading(registry, tmp_path):
    factory = Factory()
    mgr = JobManager(registry, tmp_path, worker_factory=factory)
    req = CaptureRequest(PROMPT, max_prompt_tokens=3)
    job = wait_done(mgr, mgr.start(model_id(registry, "tiny"), req).id)
    assert job.error["error"] == "prompt_too_long"
    assert "3" in job.error["message"]
    assert factory.calls == 0
    mgr.shutdown()


# -- the real worker --------------------------------------------------------------------------------


@pytest.mark.worker
def test_full_run(manager, registry):
    from neural_atlas.natlas.reader import open_natlas
    from neural_atlas.natlas.validate import validate_natlas

    job = manager.start(model_id(registry, "tiny"), CaptureRequest(PROMPT, max_new_tokens=6))
    first = asyncio.run(manager.wait_events(job.id, 0, 10.0))
    assert first and first[0].seq == 1 and first[0].data == {"state": "queued"}
    job = wait_done(manager, job.id)
    assert job.state == "complete", job.error
    assert job.model_cached is False
    assert phases(job) == ["queued", "loading", "prefill", "decoding", "finalizing"]
    assert [e.seq for e in job.events] == list(range(1, len(job.events) + 1))
    last = job.events[-1]
    assert last.type == "complete"
    assert set(last.data) == {"file", "size_bytes", "n_tokens", "stop_reason"}
    path = manager.snapshot_path(job.id)
    assert last.data["file"] == job.file == path.name and "/" not in job.file
    assert path.parent == manager.out_dir and path.stat().st_size == last.data["size_bytes"]
    assert validate_natlas(path) == []
    arc = open_natlas(path)
    assert arc.manifest["model"]["checkpoint"] == "tiny"
    assert arc.manifest["runtime"]["device"] == "cpu"
    assert arc.manifest["runtime"]["compute_dtype"] == "float32"
    assert len(arc.tokens) == last.data["n_tokens"]
    assert manager.events_after(job.id, len(job.events) - 1) == [last]
    assert asyncio.run(manager.wait_events(job.id, len(job.events), 0.2)) == []


@pytest.mark.worker
def test_busy_then_cancel_mid_decode_then_next_job(manager, registry):
    tiny = model_id(registry, "tiny")
    before = set(leftovers(manager.out_dir))
    job = manager.start(tiny, CaptureRequest(PROMPT, max_new_tokens=100))
    with pytest.raises(Busy):
        manager.start(tiny, CaptureRequest(PROMPT))
    wait_for(
        lambda: any(
            e.type == "token" and e.data["phase"] == "generated" for e in manager.get(job.id).events
        )
    )
    worker = manager._worker.process
    manager.cancel(job.id)
    job = wait_done(manager, job.id)
    assert job.state == "cancelled"
    assert manager._worker.process is worker and worker.is_alive()  # cooperative, not killed
    assert phases(job)[-1] == "cancelled" and job.events[-1].type == "phase"
    assert not any(e.type == "complete" for e in job.events)
    assert set(leftovers(manager.out_dir)) == before
    with pytest.raises(JobNotComplete):
        manager.snapshot_path(job.id)

    nxt = wait_done(manager, manager.start(tiny, CaptureRequest(PROMPT, max_new_tokens=4)).id)
    assert nxt.state == "complete", nxt.error


@pytest.mark.worker
def test_hung_worker_is_killed_and_replaced(registry, tmp_path):
    factory = Factory(hang_worker)
    mgr = JobManager(registry, tmp_path, worker_factory=factory, cancel_grace=1.0)
    try:
        tiny = model_id(registry, "tiny")
        job = mgr.start(tiny, CaptureRequest(PROMPT))
        wait_for(lambda: "prefill" in phases(mgr.get(job.id)))
        hung = mgr._worker.process
        t0 = time.monotonic()
        mgr.cancel(job.id)
        job = wait_done(mgr, job.id)
        assert job.state == "cancelled"
        assert 1.0 <= time.monotonic() - t0 < 5.0
        assert not hung.is_alive()
        nxt = wait_done(mgr, mgr.start(tiny, CaptureRequest(PROMPT, max_new_tokens=3)).id)
        assert nxt.state == "complete", nxt.error
        assert factory.calls == 2
    finally:
        mgr.shutdown()


@pytest.mark.worker
def test_dead_worker_fails_job_and_is_replaced(registry, tmp_path):
    factory = Factory(crash_worker)
    mgr = JobManager(registry, tmp_path, worker_factory=factory)
    try:
        tiny = model_id(registry, "tiny")
        job = wait_done(mgr, mgr.start(tiny, CaptureRequest(PROMPT)).id)
        assert job.state == "failed" and job.error["error"] == "capture_failed"
        assert job.error["message"]
        nxt = wait_done(mgr, mgr.start(tiny, CaptureRequest(PROMPT, max_new_tokens=3)).id)
        assert nxt.state == "complete", nxt.error
        assert factory.calls == 2
    finally:
        mgr.shutdown()


@pytest.mark.worker
def test_second_job_reuses_loaded_model(manager, registry):
    tiny = model_id(registry, "tiny")
    job = wait_done(manager, manager.start(tiny, CaptureRequest(PROMPT, max_new_tokens=2)).id)
    assert job.state == "complete" and job.model_cached is True


@pytest.mark.worker
def test_chatty_worker_ignoring_cancel_is_killed(registry, tmp_path):
    factory = Factory(chatty_worker)
    mgr = JobManager(registry, tmp_path, worker_factory=factory, cancel_grace=1.0)
    try:
        tiny = model_id(registry, "tiny")
        job = mgr.start(tiny, CaptureRequest(PROMPT))
        wait_for(lambda: any(e.type == "token" for e in mgr.get(job.id).events))
        chatty = mgr._worker.process
        t0 = time.monotonic()
        mgr.cancel(job.id)
        job = wait_done(mgr, job.id, timeout=10)
        assert job.state == "cancelled"
        assert time.monotonic() - t0 < 3.0
        assert not chatty.is_alive() and mgr._worker is None
        assert terminal_count(job) == 1
        assert leftovers(tmp_path) == []
        nxt = wait_done(mgr, mgr.start(tiny, CaptureRequest(PROMPT, max_new_tokens=3)).id)
        assert nxt.state == "complete", nxt.error
        assert factory.calls == 2
    finally:
        mgr.shutdown()


@pytest.mark.worker
def test_complete_without_file_fails_once(registry, tmp_path):
    mgr = JobManager(registry, tmp_path, worker_factory=Factory(lying_worker))
    try:
        job = wait_done(mgr, mgr.start(model_id(registry, "tiny"), CaptureRequest(PROMPT)).id)
        assert job.state == "failed" and job.error["error"] == "capture_failed"
        assert job.file is None and not any(e.type == "complete" for e in job.events)
        assert terminal_count(job) == 1
    finally:
        mgr.shutdown()


@pytest.mark.worker
def test_shutdown_reaps_worker(manager):
    proc = manager._worker.process
    pid = proc.pid
    assert proc.is_alive()
    manager.shutdown()
    assert not proc.is_alive() and proc.exitcode is not None
    status = Path(f"/proc/{pid}/status")
    assert not status.exists() or "zombie" not in status.read_text()
