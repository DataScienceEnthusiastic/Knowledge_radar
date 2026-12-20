"""FastAPI dependencies for authentication, CSRF checks, and bounded sliding-window rate limiting."""

from __future__ import annotations

import hmac
import threading
import time
from collections import OrderedDict, deque

from fastapi import Depends, Header, Request

from knowledge_radar.container import AppContainer
from knowledge_radar.domain.models import Principal
from knowledge_radar.errors import AuthorizationError, RateLimitError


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


def verify_csrf_if_cookie_auth(request: Request, container: AppContainer) -> None:
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return
    if "kr_session" not in request.cookies:
        return
    secret = container.settings.csrf_secret.get_secret_value()
    cookie_token = request.cookies.get("kr_csrf", "")
    header_token = request.headers.get("x-csrf-token", "")
    if not secret or not cookie_token or not header_token:
        raise AuthorizationError("Missing CSRF protection token.", code="csrf_rejected")
    if not hmac.compare_digest(cookie_token, header_token):
        raise AuthorizationError("Invalid CSRF token.", code="csrf_rejected")


def get_principal(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    container: AppContainer = Depends(get_container),
) -> Principal:
    verify_csrf_if_cookie_auth(request, container)
    client_host = request.client.host if request.client else None
    api_key = _extract_api_key(authorization, x_api_key)
    principal = container.authenticator.authenticate(
        api_key=api_key,
        client_host=client_host,
    )
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    limiter.check(f"{principal.tenant_id}:{client_host or 'unknown'}")
    return principal
