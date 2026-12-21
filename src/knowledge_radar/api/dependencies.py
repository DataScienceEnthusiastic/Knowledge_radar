"""FastAPI dependencies for auth, local-mode drive-by protection, and bounded rate/quota limits."""

from __future__ import annotations

import hmac
import threading
import time
from collections import OrderedDict, deque
from urllib.parse import urlparse

from fastapi import Depends, Header, Request

from knowledge_radar.container import AppContainer
from knowledge_radar.domain.enums import AuthMode
from knowledge_radar.domain.models import Principal
from knowledge_radar.errors import AuthorizationError, RateLimitError

LOCAL_MUTATION_HEADER = "x-kr-local-request"
LOCAL_SECRET_HEADER = "x-kr-local-secret"  # noqa: S105


class SlidingWindowRateLimiter:
    """Bounded per-key in-memory sliding-window limiter."""

    def __init__(self, *, requests_per_minute: int, max_keys: int = 2048) -> None:
        self.limit = requests_per_minute
        self.window_seconds = 60.0
        self.max_keys = max_keys
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                while len(self._buckets) >= self.max_keys:
                    self._buckets.popitem(last=False)
                bucket = deque()
                self._buckets[key] = bucket
            else:
                self._buckets.move_to_end(key)

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                raise RateLimitError(f"Rate limit exceeded ({self.limit} requests per minute).")
            bucket.append(now)


class TenantUsageTracker:
    """Atomic single-process per-tenant concurrency and pre-reserved token-budget tracker.

    NOTE: This limiter is process-local. Multi-worker deployments require a shared store
    (e.g., Redis or SQLite transactional ledger) to enforce global cross-worker budgets.
    """

    def __init__(
        self,
        *,
        max_concurrent: int = 4,
        max_tokens_per_minute: int = 120_000,
        max_tenants: int = 2048,
    ) -> None:
        self.max_concurrent = max_concurrent
        self.max_tokens_per_minute = max_tokens_per_minute
        self.max_tenants = max_tenants
        self._inflight: OrderedDict[str, int] = OrderedDict()
        self._reserved: OrderedDict[str, int] = OrderedDict()
        self._tokens: OrderedDict[str, deque[tuple[float, int]]] = OrderedDict()
        self._lock = threading.Lock()

    def reserve_query_budget(self, tenant_id: str, estimated_tokens: int) -> int:
        """Reserve concurrency slot AND estimated tokens upfront before calling LLM providers."""
        reserve = max(1, int(estimated_tokens))
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            used_tokens = 0
            tok_bucket = self._tokens.get(tenant_id)
            if tok_bucket is not None:
                while tok_bucket and tok_bucket[0][0] <= cutoff:
                    tok_bucket.popleft()
                used_tokens = sum(t for _, t in tok_bucket)
                self._tokens.move_to_end(tenant_id)

            inflight_reserved = self._reserved.get(tenant_id, 0)
            if used_tokens + inflight_reserved + reserve > self.max_tokens_per_minute:
                raise RateLimitError(
                    f"Tenant token budget exceeded ({self.max_tokens_per_minute} tokens/min, "
                    f"used={used_tokens}, reserved={inflight_reserved}, requested={reserve})."
                )
            current = self._inflight.get(tenant_id, 0)
            if current >= self.max_concurrent:
                raise RateLimitError(
                    f"Tenant concurrency limit exceeded ({self.max_concurrent} active queries)."
                )
            if tenant_id not in self._inflight and len(self._inflight) >= self.max_tenants:
                self._inflight.popitem(last=False)
                self._reserved.popitem(last=False)
            self._inflight[tenant_id] = current + 1
            self._reserved[tenant_id] = inflight_reserved + reserve
            self._inflight.move_to_end(tenant_id)
            self._reserved.move_to_end(tenant_id)
        return reserve

    def release_query_budget(
        self,
        tenant_id: str,
        *,
        reserved_tokens: int,
        actual_tokens: int | None,
        fallback_estimate_tokens: int | None = None,
    ) -> None:
        """Release slot and reconcile reserved tokens against actual usage or conservative estimate."""
        now = time.monotonic()
        billed = (
            int(actual_tokens)
            if actual_tokens is not None and actual_tokens >= 0
            else int(
                fallback_estimate_tokens
                if fallback_estimate_tokens is not None
                else reserved_tokens
            )
        )
        with self._lock:
            current = self._inflight.get(tenant_id, 0)
            if current <= 1:
                self._inflight.pop(tenant_id, None)
            else:
                self._inflight[tenant_id] = current - 1

            rem_reserved = self._reserved.get(tenant_id, 0) - reserved_tokens
            if rem_reserved <= 0:
                self._reserved.pop(tenant_id, None)
            else:
                self._reserved[tenant_id] = rem_reserved

            if billed > 0:
                bucket = self._tokens.get(tenant_id)
                if bucket is None:
                    while len(self._tokens) >= self.max_tenants:
                        self._tokens.popitem(last=False)
                    bucket = deque()
                    self._tokens[tenant_id] = bucket
                bucket.append((now, billed))


def get_container(request: Request) -> AppContainer:
    container: AppContainer = request.app.state.container
    return container


def _extract_api_key(
    authorization: str | None,
    x_api_key: str | None,
) -> str | None:
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def _origin_is_allowed(raw_origin: str, allowed_origins: list[str]) -> bool:
    parsed = urlparse(raw_origin.strip())
    if not parsed.scheme or not parsed.netloc:
        return False
    normalized = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
    return any(normalized == allowed.strip().rstrip("/").lower() for allowed in allowed_origins)


def verify_local_request_protection(request: Request, container: AppContainer) -> None:
    """Prevent cross-origin simple-form/drive-by requests against loopback local mode."""
    if container.settings.auth_mode != AuthMode.LOCAL:
        return
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return

    origin = request.headers.get("origin")
    if origin is not None and not _origin_is_allowed(origin, container.settings.allowed_origins):
        raise AuthorizationError(
            "Cross-origin state-changing request rejected in local mode.",
            code="origin_rejected",
        )

    referer = request.headers.get("referer")
    if (
        origin is None
        and referer is not None
        and not _origin_is_allowed(referer, container.settings.allowed_origins)
    ):
        raise AuthorizationError(
            "Cross-origin referer rejected in local mode.",
            code="origin_rejected",
        )

    configured_secret = container.settings.csrf_secret.get_secret_value().strip()
    if configured_secret:
        provided = request.headers.get(LOCAL_SECRET_HEADER, "").strip()
        if not provided or not hmac.compare_digest(provided, configured_secret):
            raise AuthorizationError(
                f"Missing or invalid {LOCAL_SECRET_HEADER} header for local mutation.",
                code="csrf_rejected",
            )
        return

    # Simple HTML forms and cross-origin multipart posts cannot set custom headers without CORS preflight.
    if request.headers.get(LOCAL_MUTATION_HEADER, "").strip() != "1":
        raise AuthorizationError(
            f"State-changing requests in local mode require '{LOCAL_MUTATION_HEADER}: 1'.",
            code="csrf_rejected",
        )


def get_principal(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    container: AppContainer = Depends(get_container),
) -> Principal:
    verify_local_request_protection(request, container)
    client_host = request.client.host if request.client else None
    api_key = _extract_api_key(authorization, x_api_key)
    principal = container.authenticator.authenticate(
        api_key=api_key,
        client_host=client_host,
    )
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    limiter.check(f"{principal.tenant_id}:{client_host or 'unknown'}")
    return principal
