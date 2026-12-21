"""Thin versioned FastAPI routes under /api/v1 plus /health and /ready."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Header, Request, Response, UploadFile, status

from knowledge_radar.api.dependencies import TenantUsageTracker, get_container, get_principal
from knowledge_radar.api.schemas import (
    DocumentResponse,
    DocumentVersionResponse,
    JobResponse,
    ProviderStatusResponse,
    QueryRequest,
    QueryResponse,
    SessionDetailResponse,
)
from knowledge_radar.container import AppContainer
from knowledge_radar.domain.models import (
    DocumentRecord,
    DocumentVersionRecord,
    IngestionJobRecord,
    Principal,
)
from knowledge_radar.errors import PayloadTooLargeError, ValidationError
from knowledge_radar.generation.providers import list_provider_statuses
from knowledge_radar.ingestion.service import IngestionRequest

router = APIRouter()
v1_router = APIRouter(prefix="/api/v1")


def _to_doc_response(doc: DocumentRecord) -> DocumentResponse:
    return DocumentResponse(
        document_id=doc.document_id,
        source_type=doc.source_type,
        original_filename=doc.original_filename,
        canonical_url=doc.canonical_url,
        title=doc.title,
        version_number=doc.version_number,
        chunk_count=doc.chunk_count,
        extraction_status=doc.extraction_status,
        warnings=doc.warnings,
        metadata=doc.metadata,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


def _to_version_response(version: DocumentVersionRecord) -> DocumentVersionResponse:
    return DocumentVersionResponse(
        version_id=version.version_id,
        document_id=version.document_id,
        version_number=version.version_number,
        content_hash=version.content_hash,
        parser_name=version.parser_name,
        parser_version=version.parser_version,
        extraction_status=version.extraction_status,
        warnings=version.warnings,
        metadata=version.metadata,
        etag=version.etag,
        last_modified=version.last_modified,
        created_at=version.created_at,
    )


def _to_job_response(job: IngestionJobRecord) -> JobResponse:
    return JobResponse(
        job_id=job.job_id,
        source_type=job.source_type,
        source_descriptor=job.source_descriptor,
        status=job.status,
        progress=job.progress,
        document_id=job.document_id,
        document_version_id=job.document_version_id,
        deduplicated=job.deduplicated,
        chunk_count=job.chunk_count,
        warnings=job.warnings,
        error_code=job.error_code,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLargeError(f"Upload exceeds maximum allowed size of {max_bytes} bytes.")
        chunks.append(chunk)
    return b"".join(chunks)


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def ready(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    db_ok = await asyncio.to_thread(container.db.ping)
    return {
        "status": "ready" if db_ok else "degraded",
        "database": "ok" if db_ok else "error",
        "embedding_model": container.embedding_provider.model_name,
        "reranker_enabled": container.settings.reranker_enabled,
        "auth_mode": container.settings.auth_mode.value,
        "allow_byok": container.settings.allow_byok,
    }


@v1_router.post(
    "/documents",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_document(
    file: UploadFile | None = File(default=None),
    url: str | None = Form(default=None),
    document_id: str | None = Form(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> JobResponse:
    if (file is None and not (url and url.strip())) or (file is not None and url and url.strip()):
        raise ValidationError("Provide exactly one of 'file' or 'url'.")

    target_doc_id = document_id.strip() if document_id and document_id.strip() else None
    if file is not None:
        raw_bytes = await _read_upload_bounded(file, container.settings.max_upload_bytes)
        req = IngestionRequest(
            filename=file.filename or "upload",
            file_bytes=raw_bytes,
            idempotency_key=idempotency_key,
            document_id=target_doc_id,
        )
    else:
        assert url is not None
        req = IngestionRequest(
            url=url.strip(),
            idempotency_key=idempotency_key,
            document_id=target_doc_id,
        )
    job = await asyncio.to_thread(container.indexing_service.submit_ingestion, principal, req)
    return _to_job_response(job)


@v1_router.get("/documents", response_model=list[DocumentResponse])
async def list_documents(
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> list[DocumentResponse]:
    docs = await asyncio.to_thread(container.indexing_service.list_documents, principal)
    return [_to_doc_response(doc) for doc in docs]


@v1_router.get("/documents/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> DocumentResponse:
    doc = await asyncio.to_thread(container.indexing_service.get_document, principal, document_id)
    return _to_doc_response(doc)


@v1_router.get("/documents/{document_id}/versions", response_model=list[DocumentVersionResponse])
async def list_document_versions(
    document_id: str,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> list[DocumentVersionResponse]:
    versions = await asyncio.to_thread(
        container.indexing_service.list_document_versions, principal, document_id
    )
    return [_to_version_response(v) for v in versions]


@v1_router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> Response:
    await asyncio.to_thread(container.indexing_service.delete_document, principal, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@v1_router.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job(
    job_id: str,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> JobResponse:
    job = await asyncio.to_thread(container.indexing_service.get_job, principal, job_id)
    return _to_job_response(job)


@v1_router.delete("/jobs/{job_id}", response_model=JobResponse)
async def cancel_job(
    job_id: str,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> JobResponse:
    job = await asyncio.to_thread(container.indexing_service.cancel_job, principal, job_id)
    return _to_job_response(job)


@v1_router.post("/query", response_model=QueryResponse)
async def run_query(
    body: QueryRequest,
    request: Request,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> QueryResponse:
    tracker: TenantUsageTracker = request.app.state.usage_tracker
    # Reserve conservative estimate upfront so racing requests cannot overshoot tenant token budget.
    est_reserve = min(
        container.settings.max_tokens_per_minute_per_tenant,
        max(
            len(body.query) // 4 + container.settings.llm_max_output_tokens,
            container.settings.estimated_tokens_reserve_per_query,
        ),
    )
    reserved = tracker.reserve_query_budget(principal.tenant_id, est_reserve)
    tokens_used: int | None = None
    fallback_est: int | None = None
    try:
        result = await container.query_service.answer(
            principal,
            body.query,
            session_id=body.session_id,
            document_ids=body.document_ids,
            provider=body.provider,
            model_override=body.model,
            api_key_override=body.api_key,
            allow_web_search=body.allow_web_search,
        )
        tokens_used = result.token_usage.total_tokens
        if result.status.value == "insufficient_evidence" and result.provider is None:
            fallback_est = 0
        elif tokens_used is None:
            fallback_est = max(1, (len(body.query) + len(result.answer)) // 4)
    except Exception:
        fallback_est = 0
        raise
    finally:
        tracker.release_query_budget(
            principal.tenant_id,
            reserved_tokens=reserved,
            actual_tokens=tokens_used,
            fallback_estimate_tokens=fallback_est,
        )
    return QueryResponse(
        status=result.status,
        answer=result.answer,
        session_id=result.session_id,
        turn_id=result.turn_id,
        original_query=result.original_query,
        rewritten_query=result.rewritten_query,
        rewrite_reason=result.rewrite_reason,
        temporal_decision=result.temporal_decision,
        citations=result.citations,
        web_comparisons=result.web_comparisons,
        verification=result.verification,
        retrieval_diagnostics=result.retrieval_diagnostics,
        provider=result.provider,
        model=result.model,
        finish_reason=result.finish_reason,
        token_usage=result.token_usage,
        stage_token_usage=result.stage_token_usage,
        latencies_ms=result.latencies_ms,
        abstention_reason=result.abstention_reason,
        warnings=result.warnings,
    )


@v1_router.get("/sessions/{session_id}", response_model=SessionDetailResponse)
async def get_session(
    session_id: str,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> SessionDetailResponse:
    session, turns = await asyncio.to_thread(
        container.session_service.get_history, principal, session_id
    )
    return SessionDetailResponse(
        session_id=session.session_id,
        title=session.title,
        turn_count=session.turn_count,
        created_at=session.created_at,
        updated_at=session.updated_at,
        expires_at=session.expires_at,
        turns=turns,
    )


@v1_router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: str,
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> Response:
    await asyncio.to_thread(container.session_service.delete_session, principal, session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@v1_router.get("/providers", response_model=list[ProviderStatusResponse])
async def get_providers(
    _principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> list[ProviderStatusResponse]:
    statuses = await list_provider_statuses(container.settings)
    return [ProviderStatusResponse.model_validate(item) for item in statuses]


@v1_router.post("/reindex")
async def reindex(
    principal: Principal = Depends(get_principal),
    container: AppContainer = Depends(get_container),
) -> dict[str, int]:
    count = await asyncio.to_thread(container.indexing_service.reindex_tenant, principal)
    return {"reindexed_chunks": count}


router.include_router(v1_router)
