"""Document & job management service enforcing tenant ownership in the service layer."""

from __future__ import annotations

from knowledge_radar.domain.models import (
    DocumentRecord,
    DocumentVersionRecord,
    IngestionJobRecord,
    Principal,
)
from knowledge_radar.errors import NotFoundError
from knowledge_radar.ingestion.service import IngestionRequest, IngestionService
from knowledge_radar.storage.repositories import DocumentRepository, JobRepository


class IndexingService:
    def __init__(
        self,
        *,
        ingestion_service: IngestionService,
        document_repo: DocumentRepository,
        job_repo: JobRepository,
    ) -> None:
        self.ingestion_service = ingestion_service
        self.document_repo = document_repo
        self.job_repo = job_repo

    def submit_ingestion(self, principal: Principal, req: IngestionRequest) -> IngestionJobRecord:
        return self.ingestion_service.submit_job(principal, req)

    def ingest_sync(self, principal: Principal, req: IngestionRequest) -> IngestionJobRecord:
        return self.ingestion_service.ingest_sync(principal, req)

    def list_documents(self, principal: Principal) -> list[DocumentRecord]:
        return self.document_repo.list_documents(principal.tenant_id)

    def get_document(self, principal: Principal, document_id: str) -> DocumentRecord:
        doc = self.document_repo.get_document(principal.tenant_id, document_id)
        if doc is None:
            raise NotFoundError("Document not found.")
        return doc

    def list_document_versions(
        self, principal: Principal, document_id: str
    ) -> list[DocumentVersionRecord]:
        # Verify the parent document exists and is owned by this tenant first.
        self.get_document(principal, document_id)
        return self.document_repo.list_versions(principal.tenant_id, document_id)

    def delete_document(self, principal: Principal, document_id: str) -> bool:
        deleted = self.document_repo.soft_delete_document(principal.tenant_id, document_id)
        if not deleted:
            raise NotFoundError("Document not found.")
        return True

    def get_job(self, principal: Principal, job_id: str) -> IngestionJobRecord:
        job = self.job_repo.get_job(principal.tenant_id, job_id)
        if job is None:
            raise NotFoundError("Ingestion job not found.")
        return job

    def cancel_job(self, principal: Principal, job_id: str) -> IngestionJobRecord:
        job = self.ingestion_service.cancel_job(principal, job_id)
        if job is None:
            raise NotFoundError("Ingestion job not found.")
        return job

    def reindex_tenant(self, principal: Principal) -> int:
        return self.ingestion_service.reindex_tenant(principal)
