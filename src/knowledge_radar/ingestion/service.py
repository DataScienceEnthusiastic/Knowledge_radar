"""Ingestion orchestration with deduplication, versioning, quotas, and bounded background jobs."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from knowledge_radar.config import Settings
from knowledge_radar.domain.enums import ExtractionStatus, JobStatus, SourceType
from knowledge_radar.domain.models import (
    ChunkRecord,
    DocumentRecord,
    DocumentVersionRecord,
    ExtractedDocument,
    IngestionJobRecord,
    Principal,
)
from knowledge_radar.errors import (
    ExtractionFailureError,
    KnowledgeRadarError,
    NotFoundError,
    PayloadTooLargeError,
    QueueFullError,
    QuotaExceededError,
    ValidationError,
)
from knowledge_radar.ingestion.chunking import TokenCounter, chunk_document, resolve_token_counter
from knowledge_radar.ingestion.image import extract_image
from knowledge_radar.ingestion.pdf import extract_pdf
from knowledge_radar.ingestion.utils import detect_source_type_from_bytes
from knowledge_radar.ingestion.webpage import extract_text_document, extract_webpage
from knowledge_radar.ingestion.youtube import extract_youtube, is_youtube_url
from knowledge_radar.logging import get_logger
from knowledge_radar.retrieval.embeddings import EmbeddingProvider
from knowledge_radar.storage.repositories import (
    ChunkRepository,
    DocumentRepository,
    JobRepository,
    PrincipalRepository,
)
from knowledge_radar.web.safe_http import HTTPFetcher, SafeHTTPClient

logger = get_logger("ingestion")


@dataclass(frozen=True)
class IngestionRequest:
    source_type: SourceType | None = None
    filename: str | None = None
    file_bytes: bytes | None = None
    url: str | None = None
    idempotency_key: str | None = None
    document_id: str | None = None
    logical_source_override: str | None = None


class IngestionService:
    """Handles upload validation, extraction, deduplication/versioning, embedding, and storage."""

    def __init__(
        self,
        *,
        settings: Settings,
        principal_repo: PrincipalRepository,
        document_repo: DocumentRepository,
        chunk_repo: ChunkRepository,
        job_repo: JobRepository,
        embedding_provider: EmbeddingProvider,
        http_client: HTTPFetcher | None = None,
        token_counter: TokenCounter | None = None,
        transcript_fetcher: Any = None,
    ) -> None:
        self.settings = settings
        self.principal_repo = principal_repo
        self.document_repo = document_repo
        self.chunk_repo = chunk_repo
        self.job_repo = job_repo
        self.embedding_provider = embedding_provider
        self.http_client = http_client or SafeHTTPClient(
            timeout_seconds=settings.web_fetch_timeout_seconds,
            max_response_bytes=settings.web_max_response_bytes,
            max_redirects=settings.web_max_redirects,
            allow_arbitrary_fetch=settings.allow_arbitrary_web_fetch,
        )
        self.token_counter = token_counter
        self.transcript_fetcher = transcript_fetcher

        self._executor = ThreadPoolExecutor(
            max_workers=settings.ingestion_workers,
            thread_name_prefix="kr-ingest",
        )
        self._queue_slots = threading.BoundedSemaphore(settings.ingestion_queue_size)
        self._cancel_events: dict[str, threading.Event] = {}
        self._tenant_active_jobs: dict[str, int] = {}
        self._cancel_lock = threading.Lock()
        self._max_jobs_per_tenant = max(1, settings.ingestion_workers)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)

    def _safe_descriptor(self, req: IngestionRequest) -> str:
        if req.filename:
            return Path(req.filename).name[:120]
        if req.url:
            return req.url.split("?", 1)[0][:180]
        return "unknown"

    def _resolve_source_type(self, req: IngestionRequest) -> SourceType:
        if req.url and req.url.strip():
            cleaned_url = req.url.strip()
            if req.source_type == SourceType.YOUTUBE or is_youtube_url(cleaned_url):
                return SourceType.YOUTUBE
            return SourceType.WEBPAGE
        if req.file_bytes is None:
            raise ValidationError("Either file content or URL must be provided.")
        if len(req.file_bytes) == 0:
            raise ValidationError("Uploaded file is empty.")
        if len(req.file_bytes) > self.settings.max_upload_bytes:
            raise PayloadTooLargeError(
                f"Upload exceeds limit of {self.settings.max_upload_bytes} bytes."
            )
        detected = detect_source_type_from_bytes(req.file_bytes[:32], filename=req.filename)
        if req.source_type is not None and req.source_type != detected:
            raise ValidationError(
                f"Declared source type '{req.source_type.value}' does not match "
                f"file content '{detected.value}'."
            )
        return detected

    def extract_only(self, req: IngestionRequest) -> ExtractedDocument:
        source_type = self._resolve_source_type(req)
        if source_type == SourceType.PDF:
            assert req.file_bytes is not None
            return extract_pdf(
                req.file_bytes,
                filename=Path(req.filename or "document.pdf").name,
                max_pages=self.settings.max_pdf_pages,
                max_extracted_chars=self.settings.max_extracted_chars,
                timeout_seconds=self.settings.ingestion_timeout_seconds,
                ocr_languages=self.settings.ocr_languages,
                ocr_scanned_text_threshold=self.settings.ocr_scanned_text_threshold,
                ocr_image_area_ratio_threshold=self.settings.ocr_image_area_ratio_threshold,
                ocr_dpi=self.settings.ocr_dpi,
            )
        if source_type == SourceType.IMAGE:
            assert req.file_bytes is not None
            return extract_image(
                req.file_bytes,
                filename=Path(req.filename or "image.png").name,
                max_pixels=self.settings.max_image_pixels,
                ocr_languages=self.settings.ocr_languages,
            )
        if source_type == SourceType.TEXT:
            assert req.file_bytes is not None
            return extract_text_document(
                req.file_bytes,
                filename=Path(req.filename or "document.txt").name,
                max_extracted_chars=self.settings.max_extracted_chars,
            )
        if source_type == SourceType.WEBPAGE:
            assert req.url is not None
            return extract_webpage(
                req.url.strip(),
                http_client=self.http_client,
                max_extracted_chars=self.settings.max_extracted_chars,
            )
        if source_type == SourceType.YOUTUBE:
            assert req.url is not None
            return extract_youtube(
                req.url.strip(),
                preferred_languages=self.settings.youtube_languages,
                http_client=self.http_client,
                transcript_fetcher=self.transcript_fetcher,
            )
        raise ValidationError(f"Unsupported source type: {source_type}")

    def ingest_sync(
        self,
        principal: Principal,
        req: IngestionRequest,
        *,
        job: IngestionJobRecord | None = None,
        cancel_event: threading.Event | None = None,
    ) -> IngestionJobRecord:
        self.principal_repo.upsert(principal)
        source_type = self._resolve_source_type(req)
        if job is None:
            if req.idempotency_key:
                existing_job = self.job_repo.get_by_idempotency_key(
                    principal.tenant_id, req.idempotency_key
                )
                if existing_job is not None:
                    return existing_job
            job = IngestionJobRecord(
                job_id=f"job_{uuid.uuid4().hex[:16]}",
                tenant_id=principal.tenant_id,
                principal_id=principal.principal_id,
                idempotency_key=req.idempotency_key,
                source_type=source_type,
                source_descriptor=self._safe_descriptor(req),
                status=JobStatus.QUEUED,
            )
            self.job_repo.create(job)
        else:
            stored_job = self.job_repo.get_job(principal.tenant_id, job.job_id)
            if (cancel_event and cancel_event.is_set()) or (
                stored_job is not None and stored_job.status == JobStatus.CANCELLED
            ):
                job.status = JobStatus.CANCELLED
                job.finished_at = job.finished_at or datetime.now(UTC)
                self.job_repo.update(job)
                return job

        job.status = JobStatus.RUNNING
        job.progress = 0.1
        job.started_at = datetime.now(UTC)
        self.job_repo.update(job)

        try:
            if cancel_event and cancel_event.is_set():
                job.status = JobStatus.CANCELLED
                job.finished_at = datetime.now(UTC)
                self.job_repo.update(job)
                return job

            target_doc: DocumentRecord | None = None
            if req.document_id:
                target_doc = self.document_repo.get_document(principal.tenant_id, req.document_id)
                if target_doc is None:
                    raise NotFoundError("Target document not found for update.")

            extracted = self.extract_only(req)
            if target_doc is not None:
                extracted.logical_source_key = target_doc.logical_source_key
            elif req.logical_source_override:
                extracted.logical_source_key = req.logical_source_override
            elif extracted.source_type in (SourceType.PDF, SourceType.IMAGE, SourceType.TEXT):
                # New file uploads create distinct logical documents unless explicitly updating an ID.
                extracted.logical_source_key = f"{extracted.source_type.value}:{uuid.uuid4().hex}"
            job.progress = 0.4
            job.warnings = list(extracted.warnings)
            self.job_repo.update(job)

            if extracted.status == ExtractionStatus.FAILED:
                raise ExtractionFailureError("Document extraction failed.")

            # Deduplicate strictly by tenant_id + SHA-256(content) + parser_version.
            dup = self.document_repo.find_active_by_content_hash(
                principal.tenant_id,
                extracted.content_hash,
                extracted.parser_version,
            )
            if dup is not None and (
                target_doc is None or dup[0].document_id == target_doc.document_id
            ):
                dup_doc, dup_ver = dup
                job.status = JobStatus.SUCCEEDED
                job.progress = 1.0
                job.document_id = dup_doc.document_id
                job.document_version_id = dup_ver.version_id
                job.chunk_count = dup_doc.chunk_count
                job.deduplicated = True
                job.finished_at = datetime.now(UTC)
                self.job_repo.update(job)
                return job

            existing_doc = target_doc or self.document_repo.get_by_logical_source(
                principal.tenant_id, extracted.logical_source_key
            )
            if existing_doc is None or existing_doc.is_deleted:
                active_docs = self.document_repo.count_active_documents(principal.tenant_id)
                if active_docs >= principal.max_documents:
                    raise QuotaExceededError(
                        f"Tenant document quota exceeded ({principal.max_documents})."
                    )

            if existing_doc is not None:
                document_id = existing_doc.document_id
                version_number = existing_doc.version_number + 1
                created_at = existing_doc.created_at
                previous_chunks = existing_doc.chunk_count if not existing_doc.is_deleted else 0
            else:
                document_id = f"doc_{uuid.uuid4().hex[:16]}"
                version_number = 1
                created_at = datetime.now(UTC)
                previous_chunks = 0

            version_id = f"ver_{uuid.uuid4().hex[:16]}"
            active_counter: TokenCounter
            tok_warning = None
            if self.token_counter is not None:
                active_counter = self.token_counter
            else:
                active_counter, tok_warning = resolve_token_counter(
                    model_name=self.settings.embedding_model,
                    cache_dir=self.settings.embedding_cache_dir,
                    allow_approximate=True,
                )
            if tok_warning is not None:
                extracted.warnings.append(tok_warning)
                job.warnings = list(extracted.warnings)
            extracted.metadata["tokenizer_name"] = active_counter.name
            extracted.metadata["tokenizer_approximate"] = active_counter.is_approximate

            drafts = chunk_document(
                extracted,
                document_id=document_id,
                document_version_id=version_id,
                target_tokens=self.settings.chunk_target_tokens,
                max_tokens=self.settings.chunk_max_tokens,
                overlap_tokens=self.settings.chunk_overlap_tokens,
                max_chunks=self.settings.max_chunks_per_document,
                token_counter=active_counter,
                embedding_model=self.settings.embedding_model,
                cache_dir=self.settings.embedding_cache_dir,
            )
            job.progress = 0.65
            self.job_repo.update(job)

            current_tenant_chunks = self.chunk_repo.count_tenant_chunks(principal.tenant_id)
            if current_tenant_chunks - previous_chunks + len(drafts) > principal.max_chunks:
                raise QuotaExceededError(f"Tenant chunk quota exceeded ({principal.max_chunks}).")

            if cancel_event and cancel_event.is_set():
                job.status = JobStatus.CANCELLED
                job.finished_at = datetime.now(UTC)
                self.job_repo.update(job)
                return job

            if drafts:
                vectors = self.embedding_provider.embed_passages([d.text for d in drafts])
                vectors = np.asarray(vectors, dtype=np.float32)
            else:
                vectors = np.empty((0, self.embedding_provider.dimension), dtype=np.float32)

            chunks = [
                ChunkRecord(
                    chunk_id=f"chk_{version_id[4:12]}_{d.chunk_index:04d}",
                    tenant_id=principal.tenant_id,
                    document_id=document_id,
                    document_version_id=version_id,
                    chunk_index=d.chunk_index,
                    text=d.text,
                    token_count=d.token_count,
                    content_hash=d.content_hash,
                    provenance=d.provenance,
                    embedding_model=self.embedding_provider.model_name,
                    embedding_version=self.embedding_provider.model_version,
                    embedding_dim=self.embedding_provider.dimension,
                )
                for d in drafts
            ]
            document = DocumentRecord(
                document_id=document_id,
                tenant_id=principal.tenant_id,
                logical_source_key=extracted.logical_source_key,
                source_type=extracted.source_type,
                original_filename=extracted.original_filename,
                canonical_url=extracted.canonical_url,
                title=extracted.title,
                current_version_id=version_id,
                version_number=version_number,
                chunk_count=len(chunks),
                extraction_status=extracted.status,
                warnings=extracted.warnings,
                metadata=extracted.metadata,
                created_at=created_at,
                updated_at=datetime.now(UTC),
            )
            version = DocumentVersionRecord(
                version_id=version_id,
                document_id=document_id,
                tenant_id=principal.tenant_id,
                version_number=version_number,
                content_hash=extracted.content_hash,
                parser_name=extracted.parser_name,
                parser_version=extracted.parser_version,
                extraction_status=extracted.status,
                warnings=extracted.warnings,
                metadata=extracted.metadata,
                etag=extracted.etag,
                last_modified=extracted.last_modified,
            )

            if cancel_event and cancel_event.is_set():
                job.status = JobStatus.CANCELLED
                job.finished_at = datetime.now(UTC)
                self.job_repo.update(job)
                return job

            self.document_repo.save_document_version_and_chunks(
                document=document,
                version=version,
                chunks=chunks,
                embeddings=vectors,
            )

            job.status = JobStatus.SUCCEEDED
            job.progress = 1.0
            job.document_id = document_id
            job.document_version_id = version_id
            job.chunk_count = len(chunks)
            job.finished_at = datetime.now(UTC)
            self.job_repo.update(job)
            logger.info(
                "ingestion_succeeded",
                extra={
                    "fields": {
                        "tenant_id": principal.tenant_id,
                        "job_id": job.job_id,
                        "document_id": document_id,
                        "version": version_number,
                        "chunks": len(chunks),
                    }
                },
            )
            return job
        except KnowledgeRadarError as exc:
            job.status = JobStatus.FAILED
            job.error_code = exc.code
            job.error_message = exc.message
            job.finished_at = datetime.now(UTC)
            self.job_repo.update(job)
            logger.warning(
                "ingestion_failed",
                extra={"fields": {"job_id": job.job_id, "error_code": exc.code}},
            )
            raise
        except Exception as exc:
            job.status = JobStatus.FAILED
            job.error_code = "ingestion_error"
            job.error_message = f"Unexpected ingestion failure: {type(exc).__name__}"
            job.finished_at = datetime.now(UTC)
            self.job_repo.update(job)
            logger.exception("ingestion_unexpected_error", extra={"fields": {"job_id": job.job_id}})
            raise ExtractionFailureError("Unexpected ingestion failure.") from exc

    def submit_job(self, principal: Principal, req: IngestionRequest) -> IngestionJobRecord:
        """Validate upfront and schedule bounded background ingestion."""
        self.principal_repo.upsert(principal)
        if req.idempotency_key:
            existing = self.job_repo.get_by_idempotency_key(
                principal.tenant_id, req.idempotency_key
            )
            if existing is not None:
                return existing

        source_type = self._resolve_source_type(req)
        with self._cancel_lock:
            active_for_tenant = self._tenant_active_jobs.get(principal.tenant_id, 0)
            if active_for_tenant >= self._max_jobs_per_tenant * 2:
                raise QueueFullError("Tenant ingestion concurrency limit reached; retry shortly.")
        if not self._queue_slots.acquire(blocking=False):
            raise QueueFullError("Ingestion queue is full; retry shortly.")

        job = IngestionJobRecord(
            job_id=f"job_{uuid.uuid4().hex[:16]}",
            tenant_id=principal.tenant_id,
            principal_id=principal.principal_id,
            idempotency_key=req.idempotency_key,
            source_type=source_type,
            source_descriptor=self._safe_descriptor(req),
            status=JobStatus.QUEUED,
        )
        try:
            self.job_repo.create(job)
        except Exception:
            self._queue_slots.release()
            raise

        cancel_event = threading.Event()
        with self._cancel_lock:
            self._cancel_events[job.job_id] = cancel_event
            self._tenant_active_jobs[principal.tenant_id] = (
                self._tenant_active_jobs.get(principal.tenant_id, 0) + 1
            )

        def _worker() -> None:
            try:
                self.ingest_sync(principal, req, job=job, cancel_event=cancel_event)
            except KnowledgeRadarError:
                pass
            finally:
                with self._cancel_lock:
                    self._cancel_events.pop(job.job_id, None)
                    remaining = self._tenant_active_jobs.get(principal.tenant_id, 1) - 1
                    if remaining <= 0:
                        self._tenant_active_jobs.pop(principal.tenant_id, None)
                    else:
                        self._tenant_active_jobs[principal.tenant_id] = remaining
                self._queue_slots.release()

        self._executor.submit(_worker)
        return job

    def cancel_job(self, principal: Principal, job_id: str) -> IngestionJobRecord | None:
        job = self.job_repo.get_job(principal.tenant_id, job_id)
        if job is None:
            return None
        with self._cancel_lock:
            event = self._cancel_events.get(job_id)
            if event is not None:
                event.set()
        if job.status == JobStatus.QUEUED:
            job.status = JobStatus.CANCELLED
            job.finished_at = datetime.now(UTC)
            self.job_repo.update(job)
        return job

    def reindex_tenant(self, principal: Principal) -> int:
        """Re-embed all active chunks atomically against the captured tenant index version."""
        captured_version, chunks, _matrix = self.chunk_repo.load_tenant_vectors(principal.tenant_id)
        if not chunks:
            return 0
        vectors = self.embedding_provider.embed_passages([c.text for c in chunks])
        self.chunk_repo.replace_tenant_embeddings(
            tenant_id=principal.tenant_id,
            chunk_ids=[c.chunk_id for c in chunks],
            embeddings=vectors,
            embedding_model=self.embedding_provider.model_name,
            embedding_version=self.embedding_provider.model_version,
            embedding_dim=self.embedding_provider.dimension,
            expected_index_version=captured_version,
        )
        return len(chunks)
