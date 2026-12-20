"""Typed application exceptions mapped to safe HTTP status codes."""

from __future__ import annotations

from typing import Any


class KnowledgeRadarError(Exception):
    """Base error with a machine-readable code and client-safe message."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}


class AuthenticationError(KnowledgeRadarError):
    status_code = 401
    code = "authentication_required"


class AuthorizationError(KnowledgeRadarError):
    status_code = 403
    code = "forbidden"


class NotFoundError(KnowledgeRadarError):
    status_code = 404
    code = "not_found"


class ValidationError(KnowledgeRadarError):
    status_code = 400
    code = "validation_error"


class PayloadTooLargeError(KnowledgeRadarError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedMediaError(KnowledgeRadarError):
    status_code = 415
    code = "unsupported_media_type"


class RateLimitError(KnowledgeRadarError):
    status_code = 429
    code = "rate_limit_exceeded"


class QuotaExceededError(KnowledgeRadarError):
    status_code = 429
    code = "quota_exceeded"


class SSRFError(KnowledgeRadarError):
    status_code = 400
    code = "ssrf_blocked"


class ExtractionFailureError(KnowledgeRadarError):
    status_code = 422
    code = "extraction_failed"


class EmbeddingIndexMismatchError(KnowledgeRadarError):
    status_code = 409
    code = "embedding_index_mismatch"


class DependencyUnavailableError(KnowledgeRadarError):
    status_code = 503
    code = "dependency_unavailable"


class ProviderUnavailableError(KnowledgeRadarError):
    status_code = 503
    code = "provider_unavailable"


class CircuitOpenError(ProviderUnavailableError):
    code = "provider_circuit_open"


class QueueFullError(KnowledgeRadarError):
    status_code = 503
    code = "ingestion_queue_full"
