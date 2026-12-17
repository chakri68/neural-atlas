"""The local lab HTTP service: request checks, errors, SSE, static UI and ``serve``."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neural_atlas import cli
from neural_atlas.capture.session import CaptureRequest
from neural_atlas.natlas.testing import save_tiny_model
from neural_atlas.server import app as app_mod
from neural_atlas.server.app import create_app
from neural_atlas.server.jobs import Busy, Event, Job, JobManager, JobNotComplete, JobNotFound
from neural_atlas.server.models import (
    ModelEntry,
    ModelRegistry,
    PrepareError,
    UnknownModel,
)

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "test-token-" + "x" * 32
JOB_ID = "0123456789abcdef0123456789abcdef"
INDEX = (
    '<!doctype html>\n<html lang="en">\n  <head>\n    <meta charset="UTF-8" />\n'
    '    <script type="module" src="./assets/app.js"></script>\n  </head>\n'
    '  <body><div id="root"></div></body>\n</html>\n'
)

ENTRY = ModelEntry(
    id="local:abcdef012345",
    label="tiny",
    source="local",
    architecture="gemma3_text",
    family="gemma",
    num_layers=3,
    size_bytes=1234,
    usable=True,
    reason=None,
)


# -- fakes ----------------------------------------------------------------------------------------


class FakeRegistry:
    def __init__(self):
        self.list_error: Exception | None = None
        self.prepare_error: Exception | None = None
        self.prepared: list[str] = []

    def list(self):
        if self.list_error is not None:
            raise self.list_error
        return [ENTRY]

    def resolve(self, id):
        raise UnknownModel(id)

    def prepare(self, repo_id, progress_cb):
        if self.prepare_error is not None:
            raise self.prepare_error
        self.prepared.append(repo_id)
        return ENTRY


class FakeJobs:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.jobs: dict[str, Job] = {}
        self.started: list[tuple[str, CaptureRequest]] = []
        self.cancelled: list[str] = []
        self.start_error: Exception | None = None
        self.started_maps: list[str] = []
        self.map_estimate_result: dict | Exception = {"seconds": 12.5, "bytes": 99}
        self.waits: list[list[Event]] = []  # scripted wait_events results, then the log
        self.shut = False

    def add(self, state="decoding", events=(), file=None) -> Job:
        job = Job(id=JOB_ID, model_id=ENTRY.id, request=CaptureRequest("hello there"))
        job.state, job.file = state, file
        job.events = [Event(i + 1, t, d) for i, (t, d) in enumerate(events)]
        self.jobs[job.id] = job
        return job

    def start(self, model_id, req):
        if self.start_error is not None:
            raise self.start_error
        self.started.append((model_id, req))
        job = Job(id="f" * 32, model_id=model_id, request=req)
        self.jobs[job.id] = job
        return job

    def start_map(self, model_id):
        if self.start_error is not None:
            raise self.start_error
        self.started_maps.append(model_id)
        job = Job(id="e" * 32, model_id=model_id, kind="map")
        self.jobs[job.id] = job
        return job

    def map_estimate(self, model_id):
        if isinstance(self.map_estimate_result, Exception):
            raise self.map_estimate_result
        return self.map_estimate_result

    def get(self, id):
        try:
            return self.jobs[id]
        except KeyError:
            raise JobNotFound(id) from None

    def cancel(self, id):
        self.get(id)
        self.cancelled.append(id)

    def events_after(self, id, seq):
        return list(self.get(id).events[seq:])

    async def wait_events(self, id, seq, timeout):
        self.get(id)
        if self.waits:
            return self.waits.pop(0)
        return self.events_after(id, seq)

    def snapshot_path(self, id):
        job = self.get(id)
        if job.state != "complete":
            raise JobNotComplete(id)
        return self.out_dir / job.file

    def shutdown(self):
        self.shut = True


# -- fixtures -----------------------------------------------------------------------------------


@pytest.fixture
def ui_dir(tmp_path):
    ui = tmp_path / "ui"
    (ui / "assets").mkdir(parents=True)
    (ui / "index.html").write_text(INDEX)
    (ui / "assets" / "app.js").write_text("console.log('hi')\n")
    (ui / "assets" / "app.css").write_text("body{}\n")
    (tmp_path / "secret.txt").write_text("top secret\n")
    (ui / "assets" / "escape.txt").symlink_to(tmp_path / "secret.txt")
    return ui


@pytest.fixture
def fakes(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    return FakeRegistry(), FakeJobs(out)


def make_client(app, **kw) -> TestClient:
    return TestClient(
        app,
        base_url=BASE,
        headers={"X-Neural-Atlas-Token": TOKEN, "Origin": BASE},
        **kw,
    )


@pytest.fixture
def client(fakes, ui_dir):
    registry, jobs = fakes
    app = create_app(registry, jobs, ui_dir, TOKEN, PORT)
    with make_client(app, raise_server_exceptions=False) as c:
        yield c


def assert_clean(resp, tmp_path):
    body = resp.text
    assert str(tmp_path) not in body
    assert "Traceback" not in body


def assert_error(resp, status, code):
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert set(body) == {"error", "message"}, body
    assert body["error"] == code
    assert isinstance(body["message"], str) and body["message"]


RUN_BODY = {"model_id": ENTRY.id, "prompt": "hello there"}

# Every /api/v1 route except /health, with a body that would otherwise be accepted.
GUARDED = [
    ("GET", "/api/v1/capabilities", None),
    ("GET", "/api/v1/models", None),
    ("POST", "/api/v1/models/prepare", {"repo_id": "a/b", "confirm_download": True}),
    ("POST", "/api/v1/runs/estimate", RUN_BODY),
    ("POST", "/api/v1/runs", RUN_BODY),
    ("GET", f"/api/v1/runs/{JOB_ID}", None),
    ("GET", f"/api/v1/runs/{JOB_ID}/events", None),
    ("POST", f"/api/v1/runs/{JOB_ID}/cancel", None),
    ("GET", f"/api/v1/runs/{JOB_ID}/snapshot", None),
    ("POST", "/api/v1/map/estimate", {"model_id": ENTRY.id}),
    ("POST", "/api/v1/maps", {"model_id": ENTRY.id}),
    ("GET", "/api/v1/maps", None),
    ("GET", "/api/v1/maps/tiny.map.json", None),
    ("PUT", "/api/v1/maps/tiny.map.json/names", {"names": {}, "approve_all": True}),
]


def call(client, method, path, body, headers):
    return client.request(method, path, json=body, headers=headers)


# -- request checks ------------------------------------------------------------------------------


@pytest.mark.parametrize(("method", "path", "body"), GUARDED)
@pytest.mark.parametrize(
    ("headers", "status", "code"),
    [
        ({"X-Neural-Atlas-Token": ""}, 401, "bad_token"),
        ({"X-Neural-Atlas-Token": TOKEN + "x"}, 401, "bad_token"),
        ({"X-Neural-Atlas-Token": TOKEN[:-1]}, 401, "bad_token"),
        ({"Host": f"evil.example:{PORT}"}, 421, "bad_host"),
        ({"Host": "127.0.0.1"}, 421, "bad_host"),
        ({"Host": "127.0.0.1:9999"}, 421, "bad_host"),
        ({"Origin": "http://evil.example"}, 403, "bad_origin"),
        ({"Origin": f"https://127.0.0.1:{PORT}"}, 403, "bad_origin"),
        ({"Origin": "null"}, 403, "bad_origin"),
        ({"Origin": "http://127.0.0.1:9999"}, 403, "bad_origin"),
    ],
)
def test_guarded_routes_reject_bad_requests_before_any_work(
    client, fakes, method, path, body, headers, status, code
):
    registry, jobs = fakes
    jobs.add()
    resp = call(client, method, path, body, headers)
    assert_error(resp, status, code)
    assert jobs.started == [] and jobs.cancelled == [] and registry.prepared == []


@pytest.mark.parametrize(("method", "path", "body"), GUARDED)
def test_missing_token_header_is_rejected(fakes, ui_dir, method, path, body):
    registry, jobs = fakes
    jobs.add()
    app = create_app(registry, jobs, ui_dir, TOKEN, PORT)
    with TestClient(app, base_url=BASE) as c:
        assert_error(c.request(method, path, json=body), 401, "bad_token")
    assert jobs.started == []


def test_check_order_is_host_then_origin_then_token(client):
    bad = {"Host": "evil.example", "Origin": "http://evil.example", "X-Neural-Atlas-Token": "x"}
    assert_error(client.get("/api/v1/models", headers=bad), 421, "bad_host")
    bad.pop("Host")
    assert_error(client.get("/api/v1/models", headers=bad), 403, "bad_origin")
    bad.pop("Origin")
    assert_error(client.get("/api/v1/models", headers=bad), 401, "bad_token")


@pytest.mark.parametrize("host", [f"127.0.0.1:{PORT}", f"localhost:{PORT}", f"[::1]:{PORT}"])
def test_good_hosts_and_matching_origins_pass(client, host):
    for origin in (f"http://{host}", None):
        headers = {"Host": host, "Origin": origin} if origin else {"Host": host}
        if origin is None:
            client.headers.pop("Origin", None)
        resp = client.get("/api/v1/models", headers=headers)
        assert resp.status_code == 200, resp.text


def test_health_needs_no_token_but_still_checks_host_and_origin(fakes, ui_dir):
    registry, jobs = fakes
    app = create_app(registry, jobs, ui_dir, TOKEN, PORT)
    with TestClient(app, base_url=BASE) as c:
        resp = c.get("/api/v1/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["api"] == 1 and body["lab"] is True and isinstance(body["version"], str)
        assert_error(c.get("/api/v1/health", headers={"Host": "evil.example"}), 421, "bad_host")
        bad_origin = {"Origin": "http://evil.example"}
        assert_error(c.get("/api/v1/health", headers=bad_origin), 403, "bad_origin")
        assert_error(c.post("/api/v1/health"), 401, "bad_token")  # only GET is exempt


def test_duplicate_host_or_token_headers_are_rejected(client):
    resp = client.get(
        "/api/v1/models", headers=[("Host", f"127.0.0.1:{PORT}"), ("Host", "evil.example")]
    )
    assert_error(resp, 421, "bad_host")
    resp = client.get(
        "/api/v1/models",
        headers=[("X-Neural-Atlas-Token", TOKEN), ("X-Neural-Atlas-Token", TOKEN)],
    )
    assert_error(resp, 401, "bad_token")


def test_unknown_api_paths_need_the_token_and_return_json_404(client):
    assert_error(client.get("/api/v1/nope", headers={"X-Neural-Atlas-Token": ""}), 401, "bad_token")
    assert_error(client.get("/api/v1/nope"), 404, "not_found")
    assert_error(client.delete("/api/v1/models"), 405, "method_not_allowed")


def test_no_cors_headers_even_for_preflight(client):
    preflight = {
        "Origin": "http://evil.example",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "x-neural-atlas-token, content-type",
    }
    for headers in (preflight, {**preflight, "Origin": BASE}):
        resp = client.options("/api/v1/runs", headers=headers)
        assert resp.status_code >= 400
        assert not [h for h in resp.headers if h.lower().startswith("access-control-")]
    for resp in (client.get("/api/v1/models"), client.get("/"), client.get("/api/v1/health")):
        assert not [h for h in resp.headers if h.lower().startswith("access-control-")]


def test_responses_forbid_framing(client):
    for resp in (client.get("/"), client.get("/api/v1/models")):
        assert resp.headers["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in resp.headers["content-security-policy"]
        assert resp.headers["x-content-type-options"] == "nosniff"


# -- endpoints with fakes -------------------------------------------------------------------------


def test_capabilities(client):
    body = client.get("/api/v1/capabilities").json()
    assert body["devices"][0] == "cpu"
    assert set(body["devices"]) <= {"cpu", "cuda", "mps"}
    assert body["limits"] == {"max_new_tokens": 128, "max_prompt_tokens": 256}
    profiles = {p["id"]: p for p in body["profiles"]}
    assert list(profiles) == ["standard", "detailed", "compact"]
    assert profiles["standard"]["enabled"] and profiles["detailed"]["enabled"]
    assert profiles["detailed"]["note"] == "Residual stream recording comes in a later release."
    assert profiles["compact"] == {
        "id": "compact",
        "label": "Compact",
        "enabled": False,
        "note": "Coming later",
    }


def test_models_lists_entries(client):
    assert client.get("/api/v1/models").json() == [asdict(ENTRY)]


def test_prepare_needs_confirmation(client, fakes):
    registry, _ = fakes
    for body in ({"repo_id": "a/b"}, {"repo_id": "a/b", "confirm_download": False}):
        assert_error(client.post("/api/v1/models/prepare", json=body), 400, "confirm_required")
    assert registry.prepared == []
    resp = client.post("/api/v1/models/prepare", json={"repo_id": "a/b", "confirm_download": True})
    assert resp.status_code == 200 and resp.json() == asdict(ENTRY)
    assert registry.prepared == ["a/b"]


def test_prepare_errors_keep_their_code(client, fakes):
    registry, _ = fakes
    registry.prepare_error = PrepareError("needs_login", "This model needs a Hugging Face login.")
    resp = client.post("/api/v1/models/prepare", json={"repo_id": "a/b", "confirm_download": True})
    assert_error(resp, 400, "needs_login")
    extra = {"repo_id": "a/b", "confirm_download": True, "token": "hf_x"}
    assert_error(client.post("/api/v1/models/prepare", json=extra), 422, "bad_request")


def test_start_run(client, fakes):
    _, jobs = fakes
    body = {**RUN_BODY, "max_new_tokens": 32, "profile": "detailed"}
    resp = client.post("/api/v1/runs", json=body)
    assert resp.status_code == 201
    assert resp.json() == {"id": "f" * 32, "state": "queued"}
    model_id, req = jobs.started[0]
    assert model_id == ENTRY.id
    assert req == CaptureRequest("hello there", max_new_tokens=32, profile="detailed")


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (Busy(), 409, "busy"),
        (UnknownModel("local:nope"), 404, "unknown_model"),
        (ValueError("New tokens must be a whole number from 1 to 128."), 422, "bad_request"),
    ],
)
def test_start_run_errors(client, fakes, error, status, code):
    _, jobs = fakes
    jobs.start_error = error
    resp = client.post("/api/v1/runs", json=RUN_BODY)
    assert_error(resp, status, code)
    if code == "bad_request":
        assert resp.json()["message"] == "New tokens must be a whole number from 1 to 128."


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": "hi"},
        {**RUN_BODY, "max_new_tokens": "64"},
        {**RUN_BODY, "max_new_tokens": 6.0},
        {**RUN_BODY, "raw": "yes"},
        {**RUN_BODY, "path": "/etc/passwd"},
        {**RUN_BODY, "prompt": 5},
        [1, 2],
    ],
)
def test_bad_bodies_get_the_error_shape(client, fakes, body, tmp_path):
    _, jobs = fakes
    resp = client.post("/api/v1/runs", json=body)
    assert_error(resp, 422, "bad_request")
    assert "detail" not in resp.text and "/etc/passwd" not in resp.text
    assert_clean(resp, tmp_path)
    assert jobs.started == []


def test_malformed_json_gets_the_error_shape(client):
    resp = client.post(
        "/api/v1/runs", content=b"{nope", headers={"Content-Type": "application/json"}
    )
    assert_error(resp, 422, "bad_request")


def test_run_summary_has_no_paths(client, fakes, tmp_path):
    _, jobs = fakes
    jobs.add(state="complete", file="20261217-090507-hello-there.natlas")
    body = client.get(f"/api/v1/runs/{JOB_ID}").json()
    assert body["id"] == JOB_ID and body["state"] == "complete"
    assert body["file"] == "20261217-090507-hello-there.natlas"
    assert body["request"]["prompt"] == "hello there"
    assert body["model_id"] == ENTRY.id
    assert "events" not in body and not any(k.startswith("_") for k in body)
    assert str(tmp_path) not in json.dumps(body)


@pytest.mark.parametrize(
    "bad_id",
    ["f" * 31, "F" * 32, "g" * 32, "../" + "f" * 29, "f" * 33, "%2e%2e%2f" + "f" * 23],
)
def test_malformed_or_unknown_run_ids_are_404(client, fakes, bad_id):
    _, jobs = fakes
    jobs.add()
    for suffix, method in (
        ("", "GET"),
        ("/events", "GET"),
        ("/cancel", "POST"),
        ("/snapshot", "GET"),
    ):
        resp = client.request(method, f"/api/v1/runs/{bad_id}{suffix}")
        # httpx folds "../" away, so that id lands on another route; none may succeed.
        assert resp.status_code in (404, 405), (bad_id, suffix, resp.text)
        assert resp.json()["error"] in ("unknown_run", "not_found", "method_not_allowed")
    assert_error(client.get(f"/api/v1/runs/{'e' * 32}"), 404, "unknown_run")


def test_cancel_is_202(client, fakes):
    _, jobs = fakes
    jobs.add()
    resp = client.post(f"/api/v1/runs/{JOB_ID}/cancel")
    assert resp.status_code == 202
    assert jobs.cancelled == [JOB_ID]


def test_snapshot_not_ready_is_409(client, fakes):
    _, jobs = fakes
    jobs.add(state="decoding")
    assert_error(client.get(f"/api/v1/runs/{JOB_ID}/snapshot"), 409, "not_ready")


def test_snapshot_download(client, fakes):
    _, jobs = fakes
    name = "20261217-090507-hello-there.natlas"
    (jobs.out_dir / name).write_bytes(b"PK\x03\x04 recording bytes")
    jobs.add(state="complete", file=name)
    resp = client.get(f"/api/v1/runs/{JOB_ID}/snapshot")
    assert resp.status_code == 200
    assert resp.content == b"PK\x03\x04 recording bytes"
    assert resp.headers["content-disposition"] == f'attachment; filename="{name}"'


def test_snapshot_outside_out_dir_is_refused(client, fakes, tmp_path):
    _, jobs = fakes
    jobs.add(state="complete", file="../secret.txt")
    (tmp_path / "secret.txt").write_text("top secret\n")
    resp = client.get(f"/api/v1/runs/{JOB_ID}/snapshot")
    assert resp.status_code in (404, 409) and "top secret" not in resp.text


def test_internal_errors_hide_details(client, fakes, tmp_path, caplog):
    registry, _ = fakes
    registry.list_error = RuntimeError(f"boom in {tmp_path}/models/secret")
    resp = client.get("/api/v1/models")
    assert resp.status_code == 500
    assert resp.json() == {
        "error": "internal",
        "message": "Something went wrong in the local runtime.",
    }
    assert_clean(resp, tmp_path)
    assert "boom" in caplog.text  # logged to the console instead


def test_lifespan_shuts_the_job_manager_down(fakes, ui_dir):
    registry, jobs = fakes
    with make_client(create_app(registry, jobs, ui_dir, TOKEN, PORT)):
        assert not jobs.shut
    assert jobs.shut


# -- SSE with fakes ---------------------------------------------------------------------------------


def parse_sse(text: str) -> list[dict]:
    out = []
    for block in text.split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        fields = dict(line.split(": ", 1) for line in block.split("\n"))
        out.append(
            {"id": int(fields["id"]), "event": fields["event"], "data": json.loads(fields["data"])}
        )
    return out


FAKE_EVENTS = [
    ("phase", {"state": "queued"}),
    ("phase", {"state": "loading"}),
    ("phase", {"state": "prefill"}),
    ("token", {"position": 0, "piece": "hi", "token_id": 5, "phase": "prompt"}),
    ("phase", {"state": "decoding"}),
    ("token", {"position": 1, "piece": "yo", "token_id": 6, "phase": "generated"}),
    ("phase", {"state": "cancelled"}),
]


def test_sse_format_headers_keepalive_and_close_after_terminal(client, fakes, monkeypatch):
    monkeypatch.setattr(app_mod, "SSE_KEEPALIVE_S", 0.01)
    _, jobs = fakes
    job = jobs.add(state="decoding", events=FAKE_EVENTS)
    jobs.waits = [[], job.events[:3]]
    resp = client.get(f"/api/v1/runs/{JOB_ID}/events")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.headers["x-accel-buffering"] == "no"
    assert resp.text.startswith(": keepalive\n\n")
    first = resp.text.split("\n\n")[1]
    assert first == 'id: 1\nevent: phase\ndata: {"state": "queued"}'
    events = parse_sse(resp.text)
    assert [e["id"] for e in events] == list(range(1, 8))
    assert events[-1] == {"id": 7, "event": "phase", "data": {"state": "cancelled"}}


@pytest.mark.parametrize("how", ["header", "query"])
def test_sse_replay_after_last_event_id(client, fakes, how):
    _, jobs = fakes
    jobs.add(state="cancelled", events=FAKE_EVENTS)
    url = f"/api/v1/runs/{JOB_ID}/events"
    if how == "header":
        resp = client.get(url, headers={"Last-Event-ID": "4"})
    else:
        resp = client.get(url, params={"last_event_id": 4})
    assert [e["id"] for e in parse_sse(resp.text)] == [5, 6, 7]
    assert parse_sse(client.get(url, headers={"Last-Event-ID": "7"}).text) == []


def test_sse_reads_the_tail_when_the_job_ends_during_a_timed_out_wait(client, fakes):
    _, jobs = fakes
    job = jobs.add(state="cancelled", events=FAKE_EVENTS)
    jobs.waits = [job.events[:5], []]  # the wait timed out just before the last two events
    events = parse_sse(client.get(f"/api/v1/runs/{JOB_ID}/events").text)
    assert [e["id"] for e in events] == list(range(1, 8))


def test_sse_rejects_bad_last_event_id(client, fakes):
    _, jobs = fakes
    jobs.add(state="cancelled", events=FAKE_EVENTS)
    for bad in ("-1", "abc", "1e3", "9" * 30):
        resp = client.get(f"/api/v1/runs/{JOB_ID}/events", headers={"Last-Event-ID": bad})
        assert_error(resp, 422, "bad_request")


# -- static UI ------------------------------------------------------------------------------------


def test_index_has_exactly_one_token_meta_right_after_head(client):
    for path in ("/", "/index.html"):
        resp = client.get(path, headers={"X-Neural-Atlas-Token": "", "Origin": ""})
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/html")
        assert resp.headers["cache-control"] == "no-store"
        metas = re.findall(r'<meta name="na-lab"[^>]*>', resp.text)
        assert metas == [f'<meta name="na-lab" content="{TOKEN}">']
        assert f'<head>\n<meta name="na-lab" content="{TOKEN}">' in resp.text or (
            f'<head><meta name="na-lab" content="{TOKEN}">' in resp.text
        )


def test_static_assets_and_404s(client):
    resp = client.get("/assets/app.js", headers={"X-Neural-Atlas-Token": ""})
    assert resp.status_code == 200 and resp.text == "console.log('hi')\n"
    assert resp.headers["content-type"].split(";")[0] in (
        "text/javascript",
        "application/javascript",
    )
    assert client.get("/assets/app.css").headers["content-type"].startswith("text/css")
    assert TOKEN not in resp.text
    for path in ("/nope.js", "/assets", "/assets/", "/assets/escape.txt", "/lab"):
        assert client.get(path).status_code == 404, path


def test_static_ui_checks_host(client):
    assert_error(client.get("/", headers={"Host": f"evil.example:{PORT}"}), 421, "bad_host")


def raw_get(app, raw_path: bytes) -> tuple[int, bytes]:
    """Send a GET whose path is exactly ``raw_path``, as uvicorn would pass it (no dot-segment
    normalisation, percent escapes decoded in ``path`` only)."""
    from urllib.parse import unquote

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": unquote(raw_path.decode("latin-1")),
        "raw_path": raw_path,
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", f"127.0.0.1:{PORT}".encode())],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", PORT),
    }
    status, body, sent_request = 0, b"", False

    async def run():
        done = asyncio.Event()

        async def receive():
            nonlocal sent_request
            if not sent_request:
                sent_request = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal status, body
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body":
                body += message.get("body", b"")
                if not message.get("more_body"):
                    done.set()

        await app(scope, receive, send)

    asyncio.run(run())
    return status, body


@pytest.mark.parametrize(
    "raw",
    [
        b"/assets/../../secret.txt",
        b"/../secret.txt",
        b"/assets/../index.html",
        b"/assets/%2e%2e/%2e%2e/secret.txt",
        b"/assets/%2E%2E/%2E%2E/secret.txt",
        b"/assets/..%2f..%2fsecret.txt",
        b"/assets/..%2F..%2Fsecret.txt",
        b"/%2e%2e%2fsecret.txt",
        b"/assets/..\\..\\secret.txt",
        b"/assets/%5c..%5csecret.txt",
        b"//etc/passwd",
        b"/assets/app.js%00.css",
    ],
)
def test_static_path_traversal_is_404(fakes, ui_dir, raw):
    registry, jobs = fakes
    app = create_app(registry, jobs, ui_dir, TOKEN, PORT)
    status, body = raw_get(app, raw)
    assert status == 404, raw
    assert b"top secret" not in body and b"root:" not in body


def test_raw_get_helper_serves_a_normal_asset(fakes, ui_dir):
    registry, jobs = fakes
    status, body = raw_get(create_app(registry, jobs, ui_dir, TOKEN, PORT), b"/assets/app.js")
    assert status == 200 and body == b"console.log('hi')\n"


def test_create_app_needs_an_index(fakes, tmp_path):
    registry, jobs = fakes
    with pytest.raises(FileNotFoundError):
        create_app(registry, jobs, tmp_path / "missing", TOKEN, PORT)


# -- serve command -------------------------------------------------------------------------------

HOST_MESSAGE = (
    "neural-atlas serve only binds to this computer (127.0.0.1); remote access is not supported."
)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "::", "example.com"])
def test_serve_refuses_non_loopback_hosts(host, ui_dir, capsys):
    assert cli.main(["serve", "--host", host, "--ui", str(ui_dir)]) == 2
    assert HOST_MESSAGE in capsys.readouterr().err


def test_serve_needs_the_built_ui(tmp_path, capsys):
    assert cli.main(["serve", "--ui", str(tmp_path / "nope")]) == 2
    assert "Build the web app first: pnpm --filter web build" in capsys.readouterr().err


def test_serve_starts_uvicorn_without_printing_the_token(tmp_path, ui_dir, monkeypatch, capsys):
    import uvicorn

    seen = {}

    def fake_run(app, **kw):
        seen["app"], seen["kw"] = app, kw

    monkeypatch.setattr(uvicorn, "run", fake_run)
    out = tmp_path / "recordings"
    models = tmp_path / "models"
    models.mkdir()
    argv = ["serve", "--ui", str(ui_dir), "--out-dir", str(out), "--models-root", str(models)]
    assert cli.main([*argv, "--port", "8799"]) == 0
    assert out.is_dir()
    assert seen["kw"]["host"] == "127.0.0.1" and seen["kw"]["port"] == 8799
    printed = capsys.readouterr()
    assert "Neural Atlas lab: http://127.0.0.1:8799/" in printed.out
    assert f"Recordings are saved in {out}" in printed.out
    with make_client(seen["app"]) as c:
        c.base_url = "http://127.0.0.1:8799"
        page = c.get("/", headers={"Host": "127.0.0.1:8799"}).text
    token = re.search(r'<meta name="na-lab" content="([^"]+)">', page).group(1)
    assert len(token) >= 40
    assert token not in printed.out and token not in printed.err


def test_serve_defaults():
    args = cli.build_parser().parse_args(["serve"])
    assert args.host == "127.0.0.1" and args.port == 8765
    assert args.models_root == [] and args.dtype == "float32"
    assert Path(args.out_dir) == Path("neural-atlas-recordings")
    assert Path(args.ui).parts[-3:] == ("apps", "web", "dist")


# -- real end to end: tiny model, real worker, SSE replay and download ---------------------------


@pytest.fixture(scope="module")
def tiny_registry(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    save_tiny_model(root / "tiny")
    return ModelRegistry([root], hf_cache=tmp_path_factory.mktemp("hub"))


def test_estimate_with_real_model_caches_the_tokenizer(
    tiny_registry, ui_dir, tmp_path, monkeypatch
):
    import transformers

    calls = []
    real = transformers.AutoTokenizer.from_pretrained

    def counting(*a, **kw):
        calls.append(kw.get("trust_remote_code"))
        return real(*a, **kw)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", counting)
    jobs = FakeJobs(tmp_path)
    app = create_app(tiny_registry, jobs, ui_dir, TOKEN, PORT)
    tiny = tiny_registry.list()[0].id
    with make_client(app) as c:
        body = {"model_id": tiny, "prompt": "hello there", "max_new_tokens": 8}
        first = c.post("/api/v1/runs/estimate", json=body)
        assert first.status_code == 200, first.text
        est = first.json()
        assert est["prompt_tokens"] > 0
        assert est["max_positions"] == est["prompt_tokens"] + 7
        assert len(est["per_layer_bytes"]) == 3
        assert est["total_bytes"] == sum(est["per_layer_bytes"])
        detailed = c.post("/api/v1/runs/estimate", json={**body, "profile": "detailed"}).json()
        assert detailed["total_bytes"] == 2 * est["total_bytes"]
        assert calls == [False]  # loaded once, never with remote code
        assert_error(
            c.post("/api/v1/runs/estimate", json={**body, "model_id": "local:nope"}),
            404,
            "unknown_model",
        )
        bad = c.post("/api/v1/runs/estimate", json={**body, "max_new_tokens": 0})
        assert_error(bad, 422, "bad_request")
        assert_clean(bad, tmp_path)


@pytest.mark.worker
def test_real_run_sse_replay_and_snapshot(tiny_registry, ui_dir, tmp_path):
    from neural_atlas.natlas.reader import open_natlas

    jobs = JobManager(tiny_registry, tmp_path / "out")
    app = create_app(tiny_registry, jobs, ui_dir, TOKEN, PORT)
    tiny = tiny_registry.list()[0].id
    with make_client(app) as c:
        resp = c.post(
            "/api/v1/runs", json={"model_id": tiny, "prompt": "hello", "max_new_tokens": 6}
        )
        assert resp.status_code == 201, resp.text
        run_id = resp.json()["id"]
        assert re.fullmatch(r"[0-9a-f]{32}", run_id)

        full = parse_sse(c.get(f"/api/v1/runs/{run_id}/events").text)  # closes at terminal
        assert [e["id"] for e in full] == list(range(1, len(full) + 1))
        assert full[-1]["event"] == "complete"
        summary = c.get(f"/api/v1/runs/{run_id}").json()
        assert summary["state"] == "complete"
        assert summary["file"] == full[-1]["data"]["file"] and "/" not in summary["file"]

        def generated(events):
            return [
                e["data"]
                for e in events
                if e["event"] == "token" and e["data"]["phase"] == "generated"
            ]

        gen = generated(full)
        assert gen and [t["position"] for t in gen] == sorted({t["position"] for t in gen})
        arc = open_natlas(jobs.snapshot_path(run_id))
        arc_gen = [t for t in arc.tokens if t["phase"] == "generated"]
        assert "".join(t["piece"] for t in gen) == "".join(t["piece"] for t in arc_gen)
        assert [t["token_id"] for t in gen] == [t["token_id"] for t in arc_gen]

        mid = (
            next(
                e["id"] for e in full if e["event"] == "token" and e["data"]["phase"] == "generated"
            )
            + 1
        )
        for k in (0, 3, mid, len(full) - 1, len(full)):
            replay = parse_sse(
                c.get(f"/api/v1/runs/{run_id}/events", headers={"Last-Event-ID": str(k)}).text
            )
            assert replay == [e for e in full if e["id"] > k], k
            before = [e for e in full if e["id"] <= k]
            assert generated(before) + generated(replay) == gen  # no duplicates, no gaps

        snap = c.get(f"/api/v1/runs/{run_id}/snapshot")
        assert snap.status_code == 200
        on_disk = jobs.snapshot_path(run_id).read_bytes()
        assert hashlib.sha256(snap.content).hexdigest() == hashlib.sha256(on_disk).hexdigest()
        assert snap.headers["content-disposition"] == f'attachment; filename="{summary["file"]}"'
        assert str(tmp_path) not in json.dumps(full) + json.dumps(summary)


def test_concurrent_first_estimates_load_the_model_once(
    tiny_registry, ui_dir, tmp_path, monkeypatch
):
    """Regression: parallel first estimates raced on transformers' lazy imports and loads."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import transformers

    calls = []
    real = transformers.AutoTokenizer.from_pretrained

    def slow(*a, **kw):
        calls.append(1)
        time.sleep(0.2)  # widen the window in which a second request would also load
        return real(*a, **kw)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", slow)
    app = create_app(tiny_registry, FakeJobs(tmp_path), ui_dir, TOKEN, PORT)
    tiny = tiny_registry.list()[0].id
    body = {"model_id": tiny, "prompt": "hello there", "max_new_tokens": 8}
    with make_client(app) as c:
        barrier = threading.Barrier(6)

        def go(_):
            barrier.wait()
            return c.post("/api/v1/runs/estimate", json=body).status_code

        with ThreadPoolExecutor(6) as pool:
            codes = list(pool.map(go, range(6)))
    assert codes == [200] * 6
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("raw", "seconds"),
    [
        (None, 0.0),
        ("60", 0.06),
        ("-5", 0.0),
        ("abc", 0.0),
        ("inf", 0.0),
        ("nan", 0.0),
        ("1e30", 5.0),
        ("99999", 5.0),
    ],
)
def test_test_token_delay_is_clamped(monkeypatch, raw, seconds):
    from neural_atlas.server.worker import _test_token_delay

    if raw is None:
        monkeypatch.delenv("NEURAL_ATLAS_TEST_TOKEN_DELAY_MS", raising=False)
    else:
        monkeypatch.setenv("NEURAL_ATLAS_TEST_TOKEN_DELAY_MS", raw)
    assert _test_token_delay() == pytest.approx(seconds)


_RACE_SCRIPT = """
import sys, threading
from pathlib import Path
from fastapi.testclient import TestClient
from neural_atlas.server.app import create_app
from neural_atlas.server.models import ModelRegistry

root, ui = Path(sys.argv[1]), Path(sys.argv[2])
reg = ModelRegistry([root], hf_cache=root / "hub")
tiny = reg.list()[0].id
class Jobs:
    def shutdown(self):
        pass


app = create_app(reg, Jobs(), ui, "t" * 40, 8765)
base = "http://127.0.0.1:8765"
hdr = {"X-Neural-Atlas-Token": "t" * 40, "Origin": base}
with TestClient(app, base_url=base, headers=hdr) as c:
    out = []
    bar = threading.Barrier(2)
    def caps():
        bar.wait(); out.append(c.get("/api/v1/capabilities").status_code)
    def est():
        bar.wait()
        out.append(c.post("/api/v1/runs/estimate",
                          json={"model_id": tiny, "prompt": "hi", "max_new_tokens": 4}).status_code)
    ts = [threading.Thread(target=f) for f in (caps, est)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print(sorted(out))
"""


def test_capabilities_and_first_estimate_in_a_fresh_process_do_not_race(ui_dir, tmp_path):
    """Regression: torch/transformers lazy imports raced between these two requests."""
    import subprocess
    import sys

    save_tiny_model(tmp_path / "tiny")
    for _ in range(3):
        done = subprocess.run(
            [sys.executable, "-c", _RACE_SCRIPT, str(tmp_path), str(ui_dir)],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "[200, 200]", done.stderr


# -- shared config/tokenizer loader and estimate error mapping ----------------------------------


@pytest.mark.worker
def test_first_estimate_racing_a_start_loads_the_model_once(
    tiny_registry, ui_dir, tmp_path, monkeypatch
):
    """Regression: the job pre-flight loaded config + tokenizer outside the estimate's lock."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import transformers

    loads = []
    real_tok = transformers.AutoTokenizer.from_pretrained

    def slow_tok(*a, **kw):
        loads.append(1)
        time.sleep(0.2)  # widen the window in which the other path would also load
        return real_tok(*a, **kw)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", slow_tok)
    jobs = JobManager(tiny_registry, tmp_path / "out")
    app = create_app(tiny_registry, jobs, ui_dir, TOKEN, PORT)
    tiny = tiny_registry.list()[0].id
    body = {"model_id": tiny, "prompt": "hello there", "max_new_tokens": 4}
    with make_client(app) as c:
        barrier = threading.Barrier(2)

        def estimate():
            barrier.wait()
            return c.post("/api/v1/runs/estimate", json=body)

        def start():
            barrier.wait()
            return c.post("/api/v1/runs", json=body)

        with ThreadPoolExecutor(2) as pool:
            est, run = pool.submit(estimate), pool.submit(start)
            est, run = est.result(), run.result()
        assert est.status_code == 200, est.text
        assert run.status_code == 201, run.text
        full = parse_sse(c.get(f"/api/v1/runs/{run.json()['id']}/events").text)
        assert full[-1]["event"] == "complete", full[-3:]
    assert len(loads) == 1  # exactly one load, shared by the estimate and the pre-flight


def test_estimate_unreadable_tokenizer_is_unsupported_model(
    tiny_registry, ui_dir, tmp_path, monkeypatch
):
    import transformers

    def corrupt(*a, **kw):
        raise Exception("data did not match any variant of untagged enum")  # noqa: TRY002

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", corrupt)
    app = create_app(tiny_registry, FakeJobs(tmp_path), ui_dir, TOKEN, PORT)
    body = {"model_id": tiny_registry.list()[0].id, "prompt": "hello"}
    with make_client(app, raise_server_exceptions=False) as c:
        resp = c.post("/api/v1/runs/estimate", json=body)
    assert_error(resp, 400, "unsupported_model")
    assert resp.json()["message"] == "This model's configuration or tokenizer could not be read."
    assert "untagged" not in resp.text


def test_estimate_value_error_is_bad_request(tiny_registry, ui_dir, tmp_path, monkeypatch):
    from neural_atlas.capture import session

    def bad(*a, **kw):
        raise ValueError("num_hidden_layers must be a positive int, got None")

    monkeypatch.setattr(session, "estimate", bad)
    app = create_app(tiny_registry, FakeJobs(tmp_path), ui_dir, TOKEN, PORT)
    body = {"model_id": tiny_registry.list()[0].id, "prompt": "hello"}
    with make_client(app, raise_server_exceptions=False) as c:
        resp = c.post("/api/v1/runs/estimate", json=body)
    assert_error(resp, 400, "bad_request")
    assert resp.json()["message"] == "num_hidden_layers must be a positive int, got None"


def test_estimate_other_errors_are_internal(tiny_registry, ui_dir, tmp_path, monkeypatch, caplog):
    from neural_atlas.capture import session

    def broken(*a, **kw):
        raise RuntimeError("unexpected bug")

    monkeypatch.setattr(session, "estimate", broken)
    app = create_app(tiny_registry, FakeJobs(tmp_path), ui_dir, TOKEN, PORT)
    body = {"model_id": tiny_registry.list()[0].id, "prompt": "hello"}
    with make_client(app, raise_server_exceptions=False) as c:
        resp = c.post("/api/v1/runs/estimate", json=body)
    assert_error(resp, 500, "internal")
    assert "unexpected bug" not in resp.text and "unexpected bug" in caplog.text


# -- maps -----------------------------------------------------------------------------------------


def write_sample_map(out_dir: Path, name="tiny.map.json", model_id="tiny", revision=None):
    import dataclasses

    from neural_atlas.mapping.mapfile import write_map

    from .test_mapping_mapfile import sample

    data = sample()
    data = dataclasses.replace(data, model={**data.model, "id": model_id, "revision": revision})
    write_map(out_dir / name, data)
    return data


def test_map_estimate(client, fakes):
    _, jobs = fakes
    resp = client.post("/api/v1/map/estimate", json={"model_id": ENTRY.id})
    assert resp.status_code == 200 and resp.json() == {"seconds": 12.5, "bytes": 99}
    jobs.map_estimate_result = UnknownModel("x")
    assert_error(client.post("/api/v1/map/estimate", json={"model_id": "x"}), 404, "unknown_model")
    from neural_atlas.server.models import ModelNotUsable

    jobs.map_estimate_result = ModelNotUsable("no")
    assert_error(
        client.post("/api/v1/map/estimate", json={"model_id": "x"}), 400, "unsupported_model"
    )
    jobs.map_estimate_result = ValueError("bad config")
    assert_error(client.post("/api/v1/map/estimate", json={"model_id": "x"}), 400, "bad_request")
    assert_error(
        client.post("/api/v1/map/estimate", json={"model_id": "x", "x": 1}), 422, "bad_request"
    )


def test_start_map(client, fakes):
    _, jobs = fakes
    resp = client.post("/api/v1/maps", json={"model_id": ENTRY.id})
    assert resp.status_code == 201
    assert resp.json() == {"id": "e" * 32, "state": "queued"}
    assert jobs.started_maps == [ENTRY.id]
    summary = client.get(f"/api/v1/runs/{'e' * 32}").json()
    assert summary["kind"] == "map" and summary["request"] is None


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [(Busy(), 409, "busy"), (UnknownModel("local:nope"), 404, "unknown_model")],
)
def test_start_map_errors(client, fakes, error, status, code):
    fakes[1].start_error = error
    assert_error(client.post("/api/v1/maps", json={"model_id": ENTRY.id}), status, code)


def test_list_and_get_maps(client, fakes):
    _, jobs = fakes
    write_sample_map(jobs.out_dir)
    (jobs.out_dir / "broken.map.json").write_text("{not json")
    (jobs.out_dir / "x.natlas").write_bytes(b"x")
    listing = client.get("/api/v1/maps").json()
    assert listing[0].pop("mtime_ns") == (jobs.out_dir / "tiny.map.json").stat().st_mtime_ns
    assert listing == [
        {
            "file": "tiny.map.json",
            "model_id": "tiny",
            "revision": None,
            "parts": 3,
            "reviewed": False,
        }
    ]
    got = client.get("/api/v1/maps/tiny.map.json")
    assert got.status_code == 200 and got.headers["content-type"].startswith("application/json")
    assert got.json()["format"] == "natlas-map"
    assert_error(client.get("/api/v1/maps/broken.map.json"), 422, "bad_map")
    assert_error(client.get("/api/v1/maps/missing.map.json"), 404, "not_found")


@pytest.mark.parametrize(
    "name",
    ["..%2f..%2fetc%2fpasswd", "..%2ftiny.map.json", "%2e%2e%2ftiny.map.json", "tiny.json",
     ".hidden.map.json", "a%5cb.map.json", "tiny.map.json%00", "TINY.map.json", "x.map.json.tmp"],
)  # fmt: skip
def test_map_file_names_are_confined(client, fakes, tmp_path, name):
    _, jobs = fakes
    write_sample_map(jobs.out_dir)
    (tmp_path / "tiny.map.json").write_bytes(jobs.out_dir.joinpath("tiny.map.json").read_bytes())
    for resp in (
        client.get(f"/api/v1/maps/{name}"),
        client.put(f"/api/v1/maps/{name}/names", json={"names": {}, "approve_all": True}),
    ):
        assert resp.status_code in (404, 405, 422), resp.text
        assert "Traceback" not in resp.text and str(tmp_path) not in resp.text


def test_map_symlink_out_of_the_folder_is_refused(client, fakes, tmp_path):
    _, jobs = fakes
    outside = tmp_path / "outside"
    outside.mkdir()
    write_sample_map(outside, "real.map.json")
    (jobs.out_dir / "link.map.json").symlink_to(outside / "real.map.json")
    assert_error(client.get("/api/v1/maps/link.map.json"), 404, "not_found")
    assert client.get("/api/v1/maps").json() == []


def test_put_names_sets_names_and_keeps_auto_names(client, fakes):
    _, jobs = fakes
    write_sample_map(jobs.out_dir)
    resp = client.put(
        "/api/v1/maps/tiny.map.json/names",
        json={"names": {"0": "  Arithmetic  "}, "approve_all": False},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["file"] == "tiny.map.json" and body["reviewed"] is False
    p0, p1 = body["parts"][0], body["parts"][1]
    assert (
        p0["name"] == "Arithmetic"
        and p0["reviewed"]
        and p0["auto_name"] == "numbers and arithmetic"
    )
    assert p1["name"] is None and not p1["reviewed"]
    on_disk = client.get("/api/v1/maps/tiny.map.json").json()["parts"]
    assert (
        on_disk[0]["name"] == "Arithmetic" and on_disk[0]["auto_name"] == "numbers and arithmetic"
    )

    resp = client.put("/api/v1/maps/tiny.map.json/names", json={"names": {}, "approve_all": True})
    body = resp.json()
    assert body["reviewed"] is True
    assert [p["name"] for p in body["parts"]] == ["Arithmetic", "tokens: 'a'", "Quiet"]
    assert client.get("/api/v1/maps").json()[0]["reviewed"] is True


@pytest.mark.parametrize(
    "body",
    [
        {"names": {"9": "x"}, "approve_all": False},  # no such part
        {"names": {"-1": "x"}, "approve_all": False},
        {"names": {"a": "x"}, "approve_all": False},
        {"names": {"\u00b2": "x"}, "approve_all": False},
        {"names": {"0": ""}, "approve_all": False},
        {"names": {"0": "   "}, "approve_all": False},
        {"names": {"0": "x" * 201}, "approve_all": False},
        {"names": {"0": 5}, "approve_all": False},
        {"names": {"0": "x"}},
        {"names": {"0": "x"}, "approve_all": "yes"},
        {"names": [], "approve_all": False},
        {"names": {"0": "x"}, "approve_all": False, "file": "../x"},
        {"names": {str(i): "x" for i in range(300)}, "approve_all": False},
    ],
)
def test_put_names_validates(client, fakes, body):
    _, jobs = fakes
    write_sample_map(jobs.out_dir)
    before = (jobs.out_dir / "tiny.map.json").read_bytes()
    resp = client.put("/api/v1/maps/tiny.map.json/names", json=body)
    assert_error(resp, 422, "bad_request")
    assert (jobs.out_dir / "tiny.map.json").read_bytes() == before  # all or nothing
