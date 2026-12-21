"""Dependency container wiring repositories, retrieval, ingestion, web, and query services."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from knowledge_radar.auth import Authenticator
from knowledge_radar.config import Settings, get_settings
from knowledge_radar.generation.providers import LLMProviderClient
from knowledge_radar.generation.router import LLMRouter, ProviderCircuitBreaker
from knowledge_radar.generation.verification import ClaimVerifier
from knowledge_radar.ingestion.chunking import TokenCounter
from knowledge_radar.ingestion.service import IngestionService
from knowledge_radar.retrieval.embeddings import EmbeddingProvider, FastEmbedProvider
from knowledge_radar.retrieval.hybrid import HybridRetriever
from knowledge_radar.retrieval.reranker import FastEmbedCrossEncoderReranker, RerankerProvider
from knowledge_radar.services.indexing import IndexingService
from knowledge_radar.services.query import QueryService
from knowledge_radar.services.sessions import SessionService
from knowledge_radar.storage.database import Database
from knowledge_radar.storage.repositories import (
    ChunkRepository,
    DocumentRepository,
    JobRepository,
    PrincipalRepository,
    SessionRepository,
)
from knowledge_radar.web.safe_http import DEFAULT_ALLOWED_PORTS, HTTPFetcher, SafeHTTPClient
from knowledge_radar.web.search import DuckDuckGoSearchProvider, SearchProvider
from knowledge_radar.web.verification import WebVerifier


@dataclass
class AppContainer:
    settings: Settings
    db: Database
    authenticator: Authenticator
    principal_repo: PrincipalRepository
    document_repo: DocumentRepository
    chunk_repo: ChunkRepository
    session_repo: SessionRepository
    job_repo: JobRepository
    embedding_provider: EmbeddingProvider
    reranker: RerankerProvider | None
    retriever: HybridRetriever
    http_client: HTTPFetcher
    search_provider: SearchProvider
    web_verifier: WebVerifier
    ingestion_service: IngestionService
    indexing_service: IndexingService
    session_service: SessionService
    llm_router: LLMRouter
    query_service: QueryService

    def close(self) -> None:
        self.ingestion_service.shutdown(wait=True)
        self.db.close()


def build_container(
    settings: Settings | None = None,
    *,
    db_path: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    reranker: RerankerProvider | None = None,
    http_client: HTTPFetcher | None = None,
    search_provider: SearchProvider | None = None,
    token_counter: TokenCounter | None = None,
    default_llm_client: LLMProviderClient | None = None,
    claim_verifier: ClaimVerifier | None = None,
    transcript_fetcher: Any = None,
) -> AppContainer:
    cfg = settings or get_settings()
    db = Database(db_path if db_path is not None else cfg.database_path)
    authenticator = Authenticator(cfg)
    principal_repo = PrincipalRepository(db)
    document_repo = DocumentRepository(db)
    chunk_repo = ChunkRepository(db)
    session_repo = SessionRepository(db, ttl_seconds=cfg.session_ttl_seconds)
    job_repo = JobRepository(db)

    expected_checksums = cfg.parsed_embedding_checksums()
    emb_provider: EmbeddingProvider = embedding_provider or FastEmbedProvider(
        model_name=cfg.embedding_model,
        model_version=cfg.embedding_version,
        cache_dir=cfg.embedding_cache_dir,
        expected_checksums=expected_checksums,
    )
    active_reranker: RerankerProvider | None = reranker
    if active_reranker is None and cfg.reranker_enabled:
        active_reranker = FastEmbedCrossEncoderReranker(
            model_name=cfg.reranker_model,
            cache_dir=cfg.embedding_cache_dir,
        )

    retriever = HybridRetriever(
        settings=cfg,
        store=chunk_repo,
        embedding_provider=emb_provider,
        reranker=active_reranker,
    )
    safe_http: HTTPFetcher = http_client or SafeHTTPClient(
        timeout_seconds=cfg.web_fetch_timeout_seconds,
        max_response_bytes=cfg.web_max_response_bytes,
        max_redirects=cfg.web_max_redirects,
        allow_arbitrary_fetch=cfg.allow_arbitrary_web_fetch,
        allowed_ports=None if cfg.allow_nonstandard_web_ports else DEFAULT_ALLOWED_PORTS,
    )
    search: SearchProvider = search_provider or DuckDuckGoSearchProvider()
    web_verifier = WebVerifier(
        search_provider=search,
        http_client=safe_http,
        max_candidates=cfg.web_max_candidates,
        token_counter=token_counter,
        embedding_model=cfg.embedding_model,
        cache_dir=cfg.embedding_cache_dir,
    )
    ingestion_service = IngestionService(
        settings=cfg,
        principal_repo=principal_repo,
        document_repo=document_repo,
        chunk_repo=chunk_repo,
        job_repo=job_repo,
        embedding_provider=emb_provider,
        http_client=safe_http,
        token_counter=token_counter,
        transcript_fetcher=transcript_fetcher,
    )
    indexing_service = IndexingService(
        ingestion_service=ingestion_service,
        document_repo=document_repo,
        job_repo=job_repo,
    )
    session_service = SessionService(cfg, session_repo)
    circuit_breaker = ProviderCircuitBreaker(
        failure_threshold=cfg.llm_circuit_failure_threshold,
        cooldown_seconds=cfg.llm_circuit_cooldown_seconds,
    )
    llm_router = LLMRouter(
        max_retries=cfg.llm_max_retries,
        circuit_breaker=circuit_breaker,
    )
    query_service = QueryService(
        settings=cfg,
        document_repo=document_repo,
        retriever=retriever,
        session_service=session_service,
        llm_router=llm_router,
        web_verifier=web_verifier,
        default_llm_client=default_llm_client,
        claim_verifier=claim_verifier,
    )
    return AppContainer(
        settings=cfg,
        db=db,
        authenticator=authenticator,
        principal_repo=principal_repo,
        document_repo=document_repo,
        chunk_repo=chunk_repo,
        session_repo=session_repo,
        job_repo=job_repo,
        embedding_provider=emb_provider,
        reranker=active_reranker,
        retriever=retriever,
        http_client=safe_http,
        search_provider=search,
        web_verifier=web_verifier,
        ingestion_service=ingestion_service,
        indexing_service=indexing_service,
        session_service=session_service,
        llm_router=llm_router,
        query_service=query_service,
    )
