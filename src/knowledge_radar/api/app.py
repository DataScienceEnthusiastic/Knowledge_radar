"""FastAPI application factory with strict CORS, trusted hosts, CSP, and safe error handling."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from knowledge_radar.api.dependencies import SlidingWindowRateLimiter, TenantUsageTracker
from knowledge_radar.api.routes import router
from knowledge_radar.config import Settings, get_settings
from knowledge_radar.container import AppContainer, build_container
from knowledge_radar.errors import KnowledgeRadarError
from knowledge_radar.logging import configure_logging, get_logger, redact_secrets, request_id_var

logger = get_logger("api")

CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "frame-ancestors 'none'; "
    "base-uri 'self';"
)


def create_app(
    settings: Settings | None = None,
    *,
    container: AppContainer | None = None,
) -> FastAPI:
    cfg = container.settings if container is not None else (settings or get_settings())
    configure_logging(cfg.log_level)
    owns_container = container is None
    app_container = container if container is not None else build_container(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_container:
                app_container.close()

    app = FastAPI(
        title="Knowledge Radar API",
        version="2.0.0-rc1",
        lifespan=lifespan,
    )
    app.state.container = app_container
    app.state.rate_limiter = SlidingWindowRateLimiter(
        requests_per_minute=cfg.rate_limit_requests_per_minute
    )
    app.state.usage_tracker = TenantUsageTracker(
        max_concurrent=cfg.max_concurrent_queries_per_tenant,
        max_tokens_per_minute=cfg.max_tokens_per_minute_per_tenant,
    )

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=cfg.trusted_hosts,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-API-Key",
            "Idempotency-Key",
            "X-KR-Local-Request",
            "X-KR-Local-Secret",
        ],
    )

    @app.middleware("http")
    async def request_context_and_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        token = request_id_var.set(req_id)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = req_id
        response.headers["Content-Security-Policy"] = CSP_POLICY
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        return response

    @app.exception_handler(KnowledgeRadarError)
    async def handle_domain_error(_request: Request, exc: KnowledgeRadarError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error_code": exc.code,
                "message": redact_secrets(exc.message),
                "request_id": request_id_var.get(),
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "unhandled_api_error", extra={"fields": {"error_type": type(exc).__name__}}
        )
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "internal_error",
                "message": "An unexpected internal error occurred.",
                "request_id": request_id_var.get(),
            },
        )

    app.include_router(router)
    return app
