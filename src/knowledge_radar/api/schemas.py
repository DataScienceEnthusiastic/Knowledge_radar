"""Pydantic v2 API request and response schemas (no tenant_id or arbitrary base_url inputs)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from knowledge_radar.domain.enums import (
    ExtractionStatus,
    JobStatus,
    ProviderId,
    QueryStatus,
    SourceType,
)
from knowledge_radar.domain.models import (
    Citation,
    ClaimComparison,
    ExtractionWarning,
    RetrievalDiagnostics,
    StageLatenciesMs,
    TemporalDecision,
    TokenUsage,
    TurnRecord,
    VerificationResult,
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QueryRequest(StrictModel):
    query: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=128)
    document_ids: list[str] | None = Field(default=None, max_length=50)
    provider: ProviderId | None = None
    model: str | None = Field(default=None, max_length=128)
    api_key: str | None = Field(default=None, max_length=256)
    allow_web_search: bool = True


class DocumentResponse(BaseModel):
    document_id: str
    source_type: SourceType
    original_filename: str | None = None
    canonical_url: str | None = None
    title: str | None = None
    version_number: int
    chunk_count: int
    extraction_status: ExtractionStatus
    warnings: list[ExtractionWarning] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class DocumentVersionResponse(BaseModel):
    version_id: str
    document_id: str
    version_number: int
    content_hash: str
    parser_name: str
    parser_version: str
    extraction_status: ExtractionStatus
    warnings: list[ExtractionWarning] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    etag: str | None = None
    last_modified: str | None = None
    created_at: datetime


class JobResponse(BaseModel):
    job_id: str
    source_type: SourceType
    source_descriptor: str
    status: JobStatus
    progress: float
    document_id: str | None = None
    document_version_id: str | None = None
    deduplicated: bool = False
    chunk_count: int = 0
    warnings: list[ExtractionWarning] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class QueryResponse(BaseModel):
    status: QueryStatus
    answer: str
    session_id: str
    turn_id: str | None = None
    original_query: str
    rewritten_query: str
    rewrite_reason: str | None = None
    temporal_decision: TemporalDecision
    citations: list[Citation] = Field(default_factory=list)
    web_comparisons: list[ClaimComparison] = Field(default_factory=list)
    verification: VerificationResult
    retrieval_diagnostics: list[RetrievalDiagnostics] = Field(default_factory=list)
    provider: ProviderId | None = None
    model: str | None = None
    finish_reason: str | None = None
    token_usage: TokenUsage
    stage_token_usage: dict[str, TokenUsage] = Field(default_factory=dict)
    latencies_ms: StageLatenciesMs
    abstention_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)


class SessionDetailResponse(BaseModel):
    session_id: str
    title: str | None = None
    turn_count: int
    created_at: datetime
    updated_at: datetime
    expires_at: datetime
    turns: list[TurnRecord] = Field(default_factory=list)


class ProviderStatusResponse(BaseModel):
    provider: str
    display_name: str
    default_model: str
    configured: bool
    requires_api_key: bool
    available: bool


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    request_id: str
