"""Domain enumerations shared across storage, services, API, UI, and evaluation."""

from __future__ import annotations

from enum import StrEnum


class AuthMode(StrEnum):
    LOCAL = "local"
    API_KEY = "api_key"


class SourceType(StrEnum):
    PDF = "pdf"
    IMAGE = "image"
    WEBPAGE = "webpage"
    YOUTUBE = "youtube"
    TEXT = "text"


class ProviderId(StrEnum):
    GEMINI = "gemini"
    OPENROUTER = "openrouter"
    NVIDIA = "nvidia"
    OLLAMA = "ollama"
    CUSTOM = "custom"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ExtractionStatus(StrEnum):
    SUCCEEDED = "succeeded"
    SUCCEEDED_WITH_WARNINGS = "succeeded_with_warnings"
    PARTIAL = "partial"
    FAILED = "failed"


class QueryStatus(StrEnum):
    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PARTIAL_TRUNCATED = "partial_truncated"


class VerificationStatus(StrEnum):
    VERIFIED = "verified"
    PARTIALLY_VERIFIED = "partially_verified"
    UNVERIFIED_CLAIMS = "unverified_claims"
    NOT_VERIFIED = "not_verified"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ClaimStatus(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    NOT_VERIFIED = "not_verified"


class TemporalIntent(StrEnum):
    STATIC = "static"
    TEMPORAL = "temporal"
    HISTORICAL = "historical"
    AMBIGUOUS = "ambiguous"


class SourceAuthority(StrEnum):
    OFFICIAL = "official"
    REFERENCE = "reference"
    MAJOR_PUBLICATION = "major_publication"
    UNKNOWN = "unknown"


class ConflictStatus(StrEnum):
    CONSISTENT = "consistent"
    CONFLICT = "conflict"
    SUPERSEDED = "superseded"
    UNCERTAIN = "uncertain"


class VerificationMode(StrEnum):
    NONE = "none"
    LLM = "llm"


class VerificationPolicy(StrEnum):
    WARN = "warn"
    REVISE = "revise"
    ABSTAIN = "abstain"
