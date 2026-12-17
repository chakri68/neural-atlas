"""The local lab HTTP service: ``/api/v1`` over the model registry and job runner, plus the UI.

This is the lab's security boundary. Every request passes ``_Guard`` (an outer ASGI layer) before
any route runs:

1. ``Host`` must name this computer on this port (blocks DNS rebinding) -> 421 ``bad_host``;
2. for ``/api/*``, an ``Origin``, if sent, must be this same origin -> 403 ``bad_origin``;
3. for ``/api/*`` except ``GET /api/v1/health``, ``X-Neural-Atlas-Token`` must equal the
   per-launch token, compared in constant time -> 401 ``bad_token``.

There is no CORS middleware, so a page on another origin can neither read responses nor send
the token header. Clients address models by registry id and runs by 32-hex id; neither ever
becomes a path here. Every error body is ``{"error": code, "message": sentence}`` with no
tracebacks or paths. The token is never logged; it appears only in the meta tag injected into
``index.html``.
"""

from __future__ import annotations

import hmac
import html
import json
import logging
import mimetypes
import re
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..capture.session import CaptureRequest
from ..mapping.mapfile import NAME_MAX, MapError
from .jobs import (
    MAX_NEW_TOKENS,
    MAX_PROMPT_TOKENS,
    TERMINAL,
    Busy,
    JobNotComplete,
    JobNotFound,
    validate_request,
)
from .loader import UnreadableModel, model_files
from .maps import MapNotFound, list_maps, read_raw, rename_parts
from .models import ModelNotUsable, PrepareError, UnknownModel

log = logging.getLogger(__name__)

API_VERSION = 1
TOKEN_HEADER = "x-neural-atlas-token"
SSE_KEEPALIVE_S = 15.0
_JOB_ID = re.compile(r"^[0-9a-f]{32}$")
_EVENT_ID = re.compile(r"^[0-9]{1,12}$")
_HEAD = re.compile(rb"<head(\s[^>]*)?>", re.IGNORECASE)
_TERMINAL_PHASES = ("cancelled", "failed")
_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".map": "application/json",
    ".svg": "image/svg+xml",
    ".wasm": "application/wasm",
    ".natlas": "application/octet-stream",
    ".woff2": "font/woff2",
    ".png": "image/png",
    ".ico": "image/x-icon",
}
# Sent with every response: the lab UI must never be framed by another page (clickjacking).
_SECURITY_HEADERS = [
    (b"x-frame-options", b"DENY"),
    (b"content-security-policy", b"frame-ancestors 'none'"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
]

MESSAGES = {
    "bad_host": "This request was not addressed to the local lab on this computer.",
    "bad_origin": "Requests from other websites are not allowed.",
    "bad_token": (
        "The lab session token is missing or wrong. "
        "Open the address printed by neural-atlas serve and reload the page."
    ),
    "unknown_model": "There is no model with this id. Refresh the model list.",
    "unknown_run": "There is no recording run with this id.",
    "busy": "Another recording is still running. Wait for it to finish or cancel it.",
    "not_ready": "This run has no finished recording.",
    "confirm_required": "Downloading a model needs your confirmation (confirm_download: true).",
    "not_found": "Not found.",
    "method_not_allowed": "This method is not allowed here.",
    "internal": "Something went wrong in the local runtime.",
    "bad_map": "This map file is damaged or was not made by this version of the lab.",
    "unreadable_model": "This model's configuration or tokenizer could not be read.",
}

PROFILES = [
    {
        "id": "standard",
        "label": "Standard",
        "enabled": True,
        "note": "All MLP layers, float16 storage, top-10.",
    },
    {
        "id": "detailed",
        "label": "Detailed",
        "enabled": True,
        "note": "Residual stream recording comes in a later release.",
    },
    {"id": "compact", "label": "Compact", "enabled": False, "note": "Coming later"},
]


def error(status: int, code: str, message: str | None = None) -> JSONResponse:
    return JSONResponse({"error": code, "message": message or MESSAGES[code]}, status_code=status)


# -- request checks -------------------------------------------------------------------------------


class _Guard:
    """Pure ASGI layer: Host, then Origin, then token; adds the security headers."""

    def __init__(self, app, token: str, port: int):
        self.app = app
        self.token = token.encode()
        self.hosts = {f"{h}:{port}".encode() for h in ("127.0.0.1", "localhost", "[::1]")}
        self.origins = {b"http://" + h for h in self.hosts}

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":  # no websockets here
            await send({"type": "websocket.close", "code": 1008})
            return
        rejection = self._check(scope)
        if rejection is not None:
            await error(rejection[0], rejection[1])(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), *_SECURITY_HEADERS]}
            await send(message)

        await self.app(scope, receive, send_with_headers)

    def _check(self, scope) -> tuple[int, str] | None:
        headers: dict[bytes, list[bytes]] = {}
        for name, value in scope["headers"]:
            headers.setdefault(name.lower(), []).append(value)
        host = headers.get(b"host", [])
        if len(host) != 1 or host[0].lower() not in self.hosts:
            return 421, "bad_host"
        path: str = scope["path"]
        if not (path == "/api" or path.startswith("/api/")):
            return None
        origin = headers.get(b"origin")
        if origin is not None and (len(origin) != 1 or origin[0].lower() not in self.origins):
            return 403, "bad_origin"
        if scope["method"] == "GET" and path == "/api/v1/health":
            return None
        token = headers.get(TOKEN_HEADER.encode(), [])
        if len(token) != 1 or not hmac.compare_digest(token[0], self.token):
            return 401, "bad_token"
        return None


# -- request bodies -------------------------------------------------------------------------------


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PrepareBody(_Body):
    repo_id: StrictStr = Field(max_length=200)
    confirm_download: StrictBool = False


class EstimateBody(_Body):
    model_id: StrictStr = Field(max_length=200)
    prompt: StrictStr = Field(max_length=20_000)
    max_new_tokens: StrictInt = 64
    max_prompt_tokens: StrictInt = MAX_PROMPT_TOKENS
    profile: Literal["standard", "detailed"] = "standard"
    raw: StrictBool = False

    def capture_request(self) -> CaptureRequest:
        return CaptureRequest(
            self.prompt,
            max_new_tokens=self.max_new_tokens,
            max_prompt_tokens=self.max_prompt_tokens,
            profile=self.profile,
            raw=self.raw,
        )


class RunBody(EstimateBody):
    pass


class MapBody(_Body):
    model_id: StrictStr = Field(max_length=200)


class NamesBody(_Body):
    # Keys are part ids as decimal strings (JSON object keys); at most 25 parts exist (k <= 24
    # plus Quiet), so a bigger object is refused before anything is read.
    names: dict[StrictStr, StrictStr] = Field(max_length=64)
    approve_all: StrictBool


# -- helpers --------------------------------------------------------------------------------------


def _version() -> str:
    try:
        return version("neural-atlas")
    except PackageNotFoundError:
        return "unknown"


def _devices() -> list[str]:
    import torch

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        devices.append("mps")
    return devices


def _validation_message(exc: RequestValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "The request is not valid."
    first = errors[0]
    loc = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
    msg = str(first.get("msg", "invalid value"))
    return (
        f"The request is not valid: {loc}: {msg}." if loc else f"The request is not valid: {msg}."
    )


def _summary(job) -> dict[str, Any]:
    """A job as JSON: the user's own prompt is included, paths never are."""
    return {
        "id": job.id,
        "kind": job.kind,
        "state": job.state,
        "model_id": job.model_id,
        "request": asdict(job.request) if job.request is not None else None,
        "created_at": job.created_at,
        "file": job.file,
        "error": job.error,
        "model_cached": job.model_cached,
        "last_event_id": len(job.events),
    }


def _is_terminal(event) -> bool:
    return event.type == "complete" or (
        event.type == "phase" and event.data.get("state") in _TERMINAL_PHASES
    )


def _sse(event) -> str:
    return f"id: {event.seq}\nevent: {event.type}\ndata: {json.dumps(event.data)}\n\n"


def _inject_token(index: bytes, token: str) -> bytes:
    meta = f'<meta name="na-lab" content="{html.escape(token, quote=True)}">'.encode()
    match = _HEAD.search(index)
    if match is None:
        raise ValueError("index.html has no <head> element")
    return index[: match.end()] + b"\n" + meta + index[match.end() :]


def _content_type(path: Path) -> str:
    known = _CONTENT_TYPES.get(path.suffix.lower())
    if known:
        return known
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


# -- the app ----------------------------------------------------------------------------------------


def create_app(registry, jobs, ui_dir: Path, token: str, port: int) -> FastAPI:
    """Build the lab app. ``ui_dir`` must hold a built ``index.html``."""
    # Import torch and transformers once, before any request thread: their lazy imports are not
    # safe to trigger concurrently (a parallel /capabilities and first /runs/estimate raced and
    # raised ImportError).
    import torch  # noqa: F401
    from transformers import AutoConfig, AutoTokenizer  # noqa: F401

    ui_root = Path(ui_dir).resolve()
    index_html = _inject_token((ui_root / "index.html").read_bytes(), token)  # FileNotFoundError

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            jobs.shutdown()

    app = FastAPI(
        lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None, title="Neural Atlas"
    )

    # -- errors --

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_req, exc: RequestValidationError):
        return error(422, "bad_request", _validation_message(exc))

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_req, exc: StarletteHTTPException):
        if exc.status_code == 405:
            return error(405, "method_not_allowed")
        if exc.status_code == 404:
            return error(404, "not_found")
        return error(exc.status_code, "bad_request", "The request could not be handled.")

    @app.exception_handler(UnknownModel)
    async def _unknown_model(_req, _exc):
        return error(404, "unknown_model")

    @app.exception_handler(JobNotFound)
    async def _unknown_run(_req, _exc):
        return error(404, "unknown_run")

    @app.exception_handler(Busy)
    async def _busy(_req, _exc):
        return error(409, "busy")

    @app.exception_handler(JobNotComplete)
    async def _not_ready(_req, _exc):
        return error(409, "not_ready")

    @app.exception_handler(MapNotFound)
    async def _map_not_found(_req, _exc):
        return error(404, "not_found")

    @app.exception_handler(MapError)
    async def _bad_map(_req, exc: MapError):
        log.warning("a map file was rejected: %s", exc)
        return error(422, "bad_map")

    @app.exception_handler(PrepareError)
    async def _prepare_error(_req, exc: PrepareError):
        return error(400, exc.code, exc.message)

    @app.exception_handler(Exception)
    async def _internal(_req, exc: Exception):
        log.error("unhandled error in the lab service", exc_info=exc)
        return error(500, "internal")

    # -- api --

    api = APIRouter(prefix="/api/v1")
    map_lock = threading.Lock()

    def job_or_404(id: str):
        if not _JOB_ID.fullmatch(id):
            raise JobNotFound(id)
        return jobs.get(id)

    @api.get("/health")
    def health():
        return {"api": API_VERSION, "version": _version(), "lab": True}

    @api.get("/capabilities")
    def capabilities():
        return {
            "devices": _devices(),
            "profiles": PROFILES,
            "limits": {"max_new_tokens": MAX_NEW_TOKENS, "max_prompt_tokens": MAX_PROMPT_TOKENS},
        }

    @api.get("/models")
    def models():
        return [asdict(e) for e in registry.list()]

    @api.post("/models/prepare")
    def prepare(body: PrepareBody):
        if body.confirm_download is not True:
            return error(400, "confirm_required")
        entry = registry.prepare(body.repo_id, lambda msg: log.info("prepare: %s", msg))
        return asdict(entry)

    @api.post("/runs/estimate")
    def run_estimate(body: EstimateBody):
        from ..capture.session import estimate

        req = body.capture_request()
        try:
            validate_request(req)
        except ValueError as exc:
            return error(422, "bad_request", str(exc))
        # Errors split by stage: reading the files -> unsupported_model; a ValueError from the
        # estimate -> bad_request; anything else reaches the 500 handler.
        try:
            cfg, tok = model_files.get(registry.resolve(body.model_id))  # UnknownModel -> 404
        except ModelNotUsable as exc:
            return error(400, "unsupported_model", exc.reason)
        except UnreadableModel:
            log.warning("could not read a model's config or tokenizer", exc_info=True)
            return error(400, "unsupported_model", MESSAGES["unreadable_model"])
        try:
            est = estimate(cfg, tok, req)
        except ValueError as exc:
            return error(400, "bad_request", str(exc))
        return asdict(est)

    @api.post("/runs", status_code=201)
    def start_run(body: RunBody):
        try:
            job = jobs.start(body.model_id, body.capture_request())
        except ValueError as exc:
            return error(422, "bad_request", str(exc))
        return {"id": job.id, "state": job.state}

    @api.post("/map/estimate")
    def map_estimate(body: MapBody):
        # Errors split by stage, as in run_estimate.
        try:
            return jobs.map_estimate(body.model_id)  # UnknownModel -> 404
        except ModelNotUsable as exc:
            return error(400, "unsupported_model", exc.reason)
        except UnreadableModel:
            log.warning("could not read a model's config or tokenizer", exc_info=True)
            return error(400, "unsupported_model", MESSAGES["unreadable_model"])
        except ValueError as exc:
            return error(400, "bad_request", str(exc))

    @api.post("/maps", status_code=201)
    def start_map(body: MapBody):
        job = jobs.start_map(body.model_id)
        return {"id": job.id, "state": job.state}

    @api.get("/maps")
    def maps():
        return list_maps(jobs.out_dir)

    @api.get("/maps/{file}")
    def get_map(file: str):
        raw, _ = read_raw(jobs.out_dir, file)  # MapNotFound -> 404, MapError -> 422
        return Response(raw, media_type="application/json")

    @api.put("/maps/{file}/names")
    def put_names(file: str, body: NamesBody):
        names: dict[int, str] = {}
        for key, name in body.names.items():
            if not (key.isascii() and key.isdecimal() and len(key) <= 3):
                return error(422, "bad_request", "A part id must be a whole number.")
            if not name.strip() or len(name.strip()) > NAME_MAX:
                return error(422, "bad_request", f"A name must be 1 to {NAME_MAX} characters.")
            names[int(key)] = name
        with map_lock:  # two saves of one file must not interleave their read and write
            try:
                data = rename_parts(jobs.out_dir, file, names, body.approve_all)
            except MapError as exc:
                return error(422, "bad_request", str(exc)[:200])
        return {
            "file": file,
            "reviewed": all(p["reviewed"] for p in data.parts),
            "parts": data.parts,
        }

    @api.get("/runs/{id}")
    def get_run(id: str):
        return _summary(job_or_404(id))

    @api.post("/runs/{id}/cancel", status_code=202)
    def cancel_run(id: str):
        job_or_404(id)
        jobs.cancel(id)
        return {"id": id, "state": jobs.get(id).state}

    @api.get("/runs/{id}/snapshot")
    def snapshot(id: str):
        job_or_404(id)
        path = Path(jobs.snapshot_path(id)).resolve()  # JobNotComplete
        out_root = Path(jobs.out_dir).resolve()
        if path.parent != out_root or not path.is_file():
            log.error("refusing to serve a recording outside the output folder")
            return error(409, "not_ready")
        return FileResponse(path, media_type="application/octet-stream", filename=path.name)

    @api.get("/runs/{id}/events")
    async def run_events(id: str, request: Request, last_event_id: str | None = None):
        job_or_404(id)
        raw = request.headers.get("last-event-id", last_event_id)
        if raw is None:
            start = 0
        elif _EVENT_ID.fullmatch(raw):
            start = int(raw)
        else:
            return error(422, "bad_request", "Last-Event-ID must be a whole number.")

        async def stream():
            seq = start
            while not await request.is_disconnected():
                events = await jobs.wait_events(id, seq, SSE_KEEPALIVE_S)
                if not events:
                    if jobs.get(id).state not in TERMINAL:
                        yield ": keepalive\n\n"
                        continue
                    # It may have ended just after the wait timed out: read the tail once more.
                    events = jobs.events_after(id, seq)
                    if not events:
                        return
                for event in events:
                    yield _sse(event)
                    seq = event.seq
                    if _is_terminal(event):
                        return

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    app.include_router(api)

    # -- static UI (Host-checked by the guard, no token) --

    def index():
        return Response(
            index_html,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/{path:path}", include_in_schema=False)
    def static(path: str, request: Request):
        raw = request.scope.get("raw_path") or b""
        decoded: str = request.scope["path"]
        if path.startswith("api/") or path == "api":
            return error(404, "not_found")
        lowered = raw.lower()
        if any(bad in lowered for bad in (b"%2e", b"%2f", b"%5c", b"%00")):
            return error(404, "not_found")
        parts = decoded.split("/")
        if any(p in (".", "..") for p in parts) or "\\" in decoded or "\x00" in decoded:
            return error(404, "not_found")
        if decoded.startswith("//"):
            return error(404, "not_found")
        rel = decoded.lstrip("/")
        if rel in ("", "index.html"):
            return index()
        try:
            target = (ui_root / rel).resolve()
        except (OSError, ValueError):
            return error(404, "not_found")
        if not target.is_relative_to(ui_root) or not target.is_file():
            return error(404, "not_found")
        if target == ui_root / "index.html":
            return index()
        return FileResponse(target, media_type=_content_type(target))

    app.add_middleware(_Guard, token=token, port=port)
    return app
