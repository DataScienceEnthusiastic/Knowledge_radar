"""Typed domain models for identity, documents, provenance, retrieval, and auditing."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from knowledge_radar.domain.enums import (
    AuthMode,
    ClaimStatus,
    ConflictStatus,
    ExtractionStatus,
    JobStatus,
    ProviderId,
    QueryStatus,
    SourceAuthority,
    SourceType,
    TemporalIntent,
    VerificationStatus,
)


def utc_now() -> datetime:
    return datetime.now(UTC)


class Principal(BaseModel):
    model_config = ConfigDict(frozen=True)

    principal_id: str
    tenant_id: str
    display_name: str
    auth_mode: AuthMode
    is_admin: bool = False
    max_documents: int = 500
    max_chunks: int = 20000


class ExtractionWarning(BaseModel):
    code: str
    message: str
    page_number: int | None = None
    recoverable: bool = True


class Provenance(BaseModel):
    document_id: str
    document_version_id: str
    source_type: SourceType
    source_label: str
    original_filename: str | None = None
    canonical_url: str | None = None
    page_number: int | None = None
    section_path: list[str] = Field(default_factory=list)
    table_id: str | None = None
    figure_id: str | None = None
    start_time_seconds: float | None = None
    end_time_seconds: float | None = None
    char_start: int | None = None
    char_end: int | None = None
    parser_name: str = ""
    parser_version: str = ""
    extraction_method: str = ""
    ocr_confidence: float | None = None
    published_at: str | None = None
    modified_at: str | None = None
    fetched_at: str | None = None
    fetched_url: str | None = None
    claimed_canonical_url: str | None = None
    web_content_hash: str | None = None
    token_count_approximate: bool = False
    authority: SourceAuthority | None = None
    bbox: tuple[float, float, float, float] | None = None
    link_targets: list[str] = Field(default_factory=list)
    offset_quality: str = "exact"


class ExtractedBlock(BaseModel):
    element_type: str
    text: str
    page_number: int | None = None
    section_path: list[str] = Field(default_factory=list)
    reading_order: int = 0
    table_id: str | None = None
    table_headers: list[str] = Field(default_factory=list)
    table_rows: list[list[str]] = Field(default_factory=list)
    figure_id: str | None = None
    start_time_seconds: float | None = None
    end_time_seconds: float | None = None
    char_start: int = 0
    char_end: int = 0
    extraction_method: str = "native"
    ocr_confidence: float | None = None
    bbox: tuple[float, float, float, float] | None = None
    link_targets: list[str] = Field(default_factory=list)


class ExtractedDocument(BaseModel):
    source_type: SourceType
    logical_source_key: str
    original_filename: str | None = None
    canonical_url: str | None = None
    title: str | None = None
    content_hash: str
    raw_char_count: int
    page_count: int | None = None
    parser_name: str
    parser_version: str
    status: ExtractionStatus = ExtractionStatus.SUCCEEDED
    blocks: list[ExtractedBlock] = Field(default_factory=list)
    warnings: list[ExtractionWarning] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    etag: str | None = None
    last_modified: str | None = None
    published_at: str | None = None
    modified_at: str | None = None
    fetched_at: str | None = None


class DocumentRecord(BaseModel):
    document_id: str
    tenant_id: str
    logical_source_key: str
    source_type: SourceType
    original_filename: str | None = None
    canonical_url: str | None = None
    title: str | None = None
    current_version_id: str | None = None
    version_number: int = 1
    chunk_count: int = 0
    extraction_status: ExtractionStatus = ExtractionStatus.SUCCEEDED
    warnings: list[ExtractionWarning] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    is_deleted: bool = False
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class DocumentVersionRecord(BaseModel):
    version_id: str
    document_id: str
    tenant_id: str
    version_number: int
    content_hash: str
    parser_name: str
    parser_version: str
    extraction_status: ExtractionStatus
    warnings: list[ExtractionWarning] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    etag: str | None = None
    last_modified: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class ChunkRecord(BaseModel):
    chunk_id: str
    tenant_id: str
    document_id: str
    document_version_id: str
    chunk_index: int
    text: str
    token_count: int
    content_hash: str
    provenance: Provenance
    embedding_model: str
    embedding_version: str
    embedding_dim: int
    created_at: datetime = Field(default_factory=utc_now)


class RetrievalDiagnostics(BaseModel):
    chunk_id: str
    document_id: str
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float
    rerank_score: float | None = None
    provenance: Provenance


class EvidenceItem(BaseModel):
    evidence_id: str
    chunk_id: str
    document_id: str
    text: str
    token_count: int
    token_count_approximate: bool = False
    is_web: bool = False
    provenance: Provenance
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class Citation(BaseModel):
    evidence_id: str
    valid: bool
    document_id: str | None = None
    logical_source_key: str | None = None
    original_filename: str | None = None
    source_label: str | None = None
    source_type: SourceType | None = None
    page_number: int | None = None
    section_path: list[str] = Field(default_factory=list)
    table_id: str | None = None
    figure_id: str | None = None
    canonical_url: str | None = None
    fetched_url: str | None = None
    claimed_canonical_url: str | None = None
    web_content_hash: str | None = None
    start_time_seconds: float | None = None
    end_time_seconds: float | None = None
    published_at: str | None = None
    modified_at: str | None = None
    authority: SourceAuthority | None = None
    bbox: tuple[float, float, float, float] | None = None
    link_targets: list[str] = Field(default_factory=list)
    offset_quality: str | None = None
    excerpt: str | None = None
    reason: str | None = None


class TokenUsage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class ClaimVerification(BaseModel):
    claim_index: int
    claim_text: str
    cited_evidence_ids: list[str] = Field(default_factory=list)
    status: ClaimStatus
    reason: str
    verifier_model: str | None = None


class VerificationResult(BaseModel):
    status: VerificationStatus
    claims: list[ClaimVerification] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    uncited_factual_claims: int = 0
    verifier: str = "deterministic_citation_only"
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    policy_applied: str = "warn"
    revised: bool = False


class WebSource(BaseModel):
    url: str
    canonical_url: str
    fetched_url: str | None = None
    final_url: str | None = None
    claimed_canonical_url: str | None = None
    title: str
    snippet: str
    content: str
    published_at: str | None = None
    modified_at: str | None = None
    fetched_at: str
    authority: SourceAuthority = SourceAuthority.UNKNOWN
    content_hash: str
    warnings: list[str] = Field(default_factory=list)


class ClaimComparison(BaseModel):
    entity_or_topic: str
    document_claim: str
    web_claim: str
    document_date: str | None = None
    web_date: str | None = None
    status: ConflictStatus
    reason: str


class TemporalDecision(BaseModel):
    intent: TemporalIntent
    should_search_web: bool
    confidence: float
    reason: str
    method: str
    matched_signals: list[str] = Field(default_factory=list)
    classifier_token_usage: TokenUsage = Field(default_factory=TokenUsage)


class StageLatenciesMs(BaseModel):
    query_rewrite: float = 0.0
    temporal_classification: float = 0.0
    retrieval: float = 0.0
    rerank: float = 0.0
    web_search: float = 0.0
    web_fetch: float = 0.0
    generation: float = 0.0
    verification: float = 0.0
    total: float = 0.0


class SessionRecord(BaseModel):
    session_id: str
    tenant_id: str
    principal_id: str
    title: str | None = None
    turn_count: int = 0
    total_chars: int = 0
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime = Field(default_factory=utc_now)


class TurnRecord(BaseModel):
    turn_id: str
    session_id: str
    tenant_id: str
    turn_index: int
    original_query: str
    rewritten_query: str
    rewrite_reason: str | None = None
    answer: str
    status: QueryStatus
    evidence_ids: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    provider: ProviderId | None = None
    model: str | None = None
    finish_reason: str | None = None
    verification_status: VerificationStatus = VerificationStatus.NOT_VERIFIED
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    latencies_ms: StageLatenciesMs = Field(default_factory=StageLatenciesMs)
    created_at: datetime = Field(default_factory=utc_now)


class IngestionJobRecord(BaseModel):
    job_id: str
    tenant_id: str
    principal_id: str
    idempotency_key: str | None = None
    source_type: SourceType
    source_descriptor: str
    status: JobStatus = JobStatus.QUEUED
    progress: float = 0.0
    document_id: str | None = None
    document_version_id: str | None = None
    deduplicated: bool = False
    chunk_count: int = 0
    warnings: list[ExtractionWarning] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None


class EvaluationRunRecord(BaseModel):
    run_id: str
    git_commit: str
    dataset_name: str
    dataset_version: str
    dataset_hash: str
    split: str
    config_hash: str
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    started_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None
    result_paths: list[str] = Field(default_factory=list)
    summary_metrics: dict[str, Any] = Field(default_factory=dict)


class QueryResult(BaseModel):
    status: QueryStatus
    answer: str
    session_id: str
    turn_id: str | None = None
    original_query: str
    rewritten_query: str
    rewrite_reason: str | None = None
    temporal_decision: TemporalDecision
    citations: list[Citation] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    web_comparisons: list[ClaimComparison] = Field(default_factory=list)
    verification: VerificationResult
    retrieval_diagnostics: list[RetrievalDiagnostics] = Field(default_factory=list)
    provider: ProviderId | None = None
    model: str | None = None
    finish_reason: str | None = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    stage_token_usage: dict[str, TokenUsage] = Field(default_factory=dict)
    latencies_ms: StageLatenciesMs = Field(default_factory=StageLatenciesMs)
    abstention_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)
