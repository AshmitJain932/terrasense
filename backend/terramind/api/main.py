"""FastAPI application factory."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .. import __version__
from ..config import get_settings
from ..security.ratelimit import limiter


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        d = {"ts": self.formatTime(r), "level": r.levelname, "logger": r.name, "msg": r.getMessage()}
        for k in ("request_id", "path", "status", "ms", "method"):
            if hasattr(r, k):
                d[k] = getattr(r, k)
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)
        return json.dumps(d)


def setup_logging():
    h = logging.StreamHandler()
    h.setFormatter(JsonFormatter())
    root = logging.getLogger()
    if not any(isinstance(x.formatter, JsonFormatter) for x in root.handlers):
        root.handlers = [h]
    root.setLevel(logging.INFO)


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "geolocation=(), camera=(), microphone=()",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data: blob: https://tiles.maps.eox.at; "
        "style-src 'self' 'unsafe-inline'; script-src 'self'; worker-src 'self' blob:; "
        "connect-src 'self' blob: https://tiles.maps.eox.at; object-src 'none'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'"
    ),
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
}


def create_app(start_worker: bool | None = None) -> FastAPI:
    s = get_settings()
    if s.env != "test":
        setup_logging()
    log = logging.getLogger("terramind.api")
    worker = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal worker
        run = start_worker if start_worker is not None else (s.env == "development")
        if run:
            from ..worker import EmbeddedWorker

            worker = EmbeddedWorker()
            worker.start()
            log.info("embedded worker started")
        yield
        if worker:
            worker.stop()

    app = FastAPI(
        title="TerraMind Verify API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "PATCH"],
        allow_headers=["Authorization", "Content-Type", "X-Org-Id"],
    )

    @app.middleware("http")
    async def guard(request: Request, call_next):
        rid = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        path = request.url.path
        if path.startswith("/api/") and path != "/api/health":
            ip = request.client.host if request.client else "unknown"
            is_auth = path.startswith("/api/auth/login") or path.startswith("/api/auth/register")
            lim = s.auth_rate_limit_per_minute if is_auth else s.rate_limit_per_minute
            ok, retry = limiter.allow(f"{ip}:{'auth' if is_auth else 'api'}", lim)
            if not ok:
                return JSONResponse(
                    {"detail": "rate limit exceeded"}, status_code=429, headers={"Retry-After": str(int(retry) + 1)}
                )
        try:
            resp = await call_next(request)
        except Exception:
            log.exception("unhandled error", extra={"request_id": rid, "path": path})
            resp = JSONResponse({"detail": "internal server error", "request_id": rid}, status_code=500)
        for k, v in SECURITY_HEADERS.items():
            resp.headers.setdefault(k, v)
        resp.headers["X-Request-ID"] = rid
        if path.startswith("/api/"):
            log.info(
                "request",
                extra={
                    "request_id": rid,
                    "path": path,
                    "method": request.method,
                    "status": resp.status_code,
                    "ms": round((time.perf_counter() - t0) * 1000, 1),
                },
            )
        return resp

    from .routers import analyses, assistant, auth, flood, imagery, projects, reports, system

    for r in (
        auth.router,
        projects.router,
        projects.areas_router,
        imagery.router,
        imagery.jobs_router,
        analyses.router,
        analyses.obs_router,
        analyses.events_router,
        system.router,
        assistant.router,
        reports.router,
        flood.router,
    ):
        app.include_router(r)

    dist = s.frontend_dist
    if dist.exists():
        from fastapi.staticfiles import StaticFiles

        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            if full_path.startswith("api/"):
                return JSONResponse({"detail": "not found"}, status_code=404)
            p = (dist / full_path).resolve()
            if full_path and dist.resolve() in p.parents and p.is_file():
                return FileResponse(p)
            return FileResponse(dist / "index.html")

    return app


app = create_app()
