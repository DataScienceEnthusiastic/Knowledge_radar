"""Production hybrid retriever: tenant-scoped exact cosine + inverted-index BM25 + RRF."""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from knowledge_radar.config import Settings
from knowledge_radar.domain.models import ChunkRecord, EvidenceItem, RetrievalDiagnostics
from knowledge_radar.errors import EmbeddingIndexMismatchError
from knowledge_radar.retrieval.bm25 import BM25InvertedIndex
from knowledge_radar.retrieval.embeddings import EmbeddingProvider
from knowledge_radar.retrieval.reranker import RerankerProvider
from knowledge_radar.storage.repositories import VectorChunkStore

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def _jaccard(a_tokens: set[str], b_tokens: set[str]) -> float:
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


@dataclass
class _CachedTenantIndex:
    index_version: int
    chunks: list[ChunkRecord]
    matrix: np.ndarray
    bm25: BM25InvertedIndex


@dataclass
class RetrievalOutput:
    evidence: list[EvidenceItem]
    diagnostics: list[RetrievalDiagnostics]
    retrieval_latency_ms: float
    rerank_latency_ms: float
    insufficient_evidence: bool
    abstention_reason: str | None


class HybridRetriever:
    """Shared retriever used identically by FastAPI, Streamlit, and evaluation runners."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: VectorChunkStore,
        embedding_provider: EmbeddingProvider,
        reranker: RerankerProvider | None = None,
        cache_maxsize: int = 32,
    ) -> None:
        self.settings = settings
        self.store = store
        self.embedding_provider = embedding_provider
        self.reranker = reranker
        self._cache: OrderedDict[tuple[str, tuple[str, ...] | None], _CachedTenantIndex] = (
            OrderedDict()
        )
        self._cache_maxsize = cache_maxsize
        self._lock = threading.Lock()

    def _get_index(
        self,
        tenant_id: str,
        document_ids: list[str] | None,
    ) -> _CachedTenantIndex:
        doc_key = tuple(sorted(set(document_ids))) if document_ids is not None else None
        cache_key = (tenant_id, doc_key)
        current_version = self.store.get_index_version(tenant_id)

        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None and cached.index_version == current_version:
                self._cache.move_to_end(cache_key)
                return cached

        loaded_version, chunks, matrix = self.store.load_tenant_vectors(
            tenant_id, document_ids=list(doc_key) if doc_key is not None else None
        )
        bm25 = BM25InvertedIndex.build([c.text for c in chunks])
        entry = _CachedTenantIndex(
            index_version=loaded_version,
            chunks=chunks,
            matrix=matrix,
            bm25=bm25,
        )
        with self._lock:
            self._cache[cache_key] = entry
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self._cache_maxsize:
                self._cache.popitem(last=False)
        return entry

    def retrieve(
        self,
        *,
        tenant_id: str,
        query: str,
        document_ids: list[str] | None = None,
        strategy: str = "hybrid",
        top_k: int | None = None,
        apply_threshold: bool = True,
        apply_diversity: bool = True,
        max_tokens: int | None = None,
        use_reranker: bool | None = None,
    ) -> RetrievalOutput:
        """Execute tenant-filtered retrieval using dense, BM25, or hybrid RRF."""
        t0 = time.perf_counter()
        if strategy not in ("hybrid", "dense", "bm25"):
            raise ValueError(f"Unsupported retrieval strategy: {strategy}")

        limit = top_k if top_k is not None else self.settings.max_evidence_chunks
        token_budget = max_tokens if max_tokens is not None else self.settings.max_evidence_tokens
        pool_k = max(self.settings.candidate_pool_k, limit)
        rerank_active = (
            self.settings.reranker_enabled if use_reranker is None else use_reranker
        ) and self.reranker is not None

        index = self._get_index(tenant_id, document_ids)
        if not index.chunks:
            return RetrievalOutput(
                evidence=[],
                diagnostics=[],
                retrieval_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                rerank_latency_ms=0.0,
                insufficient_evidence=True,
                abstention_reason="No documents are indexed for this tenant or filter.",
            )

        dense_ranks: dict[int, int] = {}
        dense_scores: dict[int, float] = {}
        bm25_ranks: dict[int, int] = {}
        bm25_scores: dict[int, float] = {}

        if strategy in ("hybrid", "dense"):
            q_vec = self.embedding_provider.embed_query(query)
            if index.matrix.shape[1] != q_vec.shape[0]:
                raise EmbeddingIndexMismatchError(
                    "Query embedding dimension does not match stored tenant index."
                )
            raw_sims = index.matrix @ q_vec
            k_dense = min(pool_k, len(index.chunks))
            top_dense_idx = np.argsort(raw_sims)[::-1][:k_dense]
            for rank, doc_idx in enumerate(top_dense_idx, start=1):
                idx_int = int(doc_idx)
                dense_ranks[idx_int] = rank
                dense_scores[idx_int] = round(float(raw_sims[idx_int]), 6)

        if strategy in ("hybrid", "bm25"):
            for rank, (doc_idx, score) in enumerate(
                index.bm25.search(query, top_k=pool_k), start=1
            ):
                bm25_ranks[doc_idx] = rank
                bm25_scores[doc_idx] = score

        candidate_indices = set(dense_ranks) | set(bm25_ranks)
        rrf_scores: dict[int, float] = {}
        for doc_idx in candidate_indices:
            score = 0.0
            if doc_idx in dense_ranks:
                score += 1.0 / (self.settings.rrf_k + dense_ranks[doc_idx])
            if doc_idx in bm25_ranks:
                score += 1.0 / (self.settings.rrf_k + bm25_ranks[doc_idx])
            rrf_scores[doc_idx] = round(score, 6)

        if strategy == "dense":
            ordered_indices = sorted(
                candidate_indices, key=lambda i: dense_scores.get(i, -1.0), reverse=True
            )
        elif strategy == "bm25":
            ordered_indices = sorted(
                candidate_indices, key=lambda i: bm25_scores.get(i, 0.0), reverse=True
            )
        else:
            ordered_indices = sorted(
                candidate_indices,
                key=lambda i: (rrf_scores[i], bm25_scores.get(i, 0.0), dense_scores.get(i, -1.0)),
                reverse=True,
            )

        retrieval_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        rerank_scores: dict[int, float] = {}
        rerank_latency_ms = 0.0
        if rerank_active and ordered_indices:
            assert self.reranker is not None
            rerank_pool = ordered_indices[: self.settings.reranker_candidate_k]
            t_rerank = time.perf_counter()
            scores = self.reranker.rerank(query, [index.chunks[i].text for i in rerank_pool])
            rerank_latency_ms = round((time.perf_counter() - t_rerank) * 1000.0, 3)
            for doc_idx, score in zip(rerank_pool, scores, strict=True):
                rerank_scores[doc_idx] = round(score, 6)
            rerank_pool_sorted = sorted(rerank_pool, key=lambda i: rerank_scores[i], reverse=True)
            ordered_indices = [*rerank_pool_sorted, *ordered_indices[len(rerank_pool) :]]

        # Calibrated evidence gating: abstain if best match is weak under active signals.
        if apply_threshold and ordered_indices:
            top_dense = max(dense_scores.values(), default=-1.0)
            top_bm25 = max(bm25_scores.values(), default=0.0)
            top_rrf = max(rrf_scores.values(), default=0.0)
            weak_dense = top_dense < self.settings.min_dense_score
            weak_bm25 = top_bm25 < self.settings.min_bm25_score
            if strategy == "dense" and weak_dense:
                return RetrievalOutput(
                    evidence=[],
                    diagnostics=[],
                    retrieval_latency_ms=retrieval_latency_ms,
                    rerank_latency_ms=rerank_latency_ms,
                    insufficient_evidence=True,
                    abstention_reason=(
                        f"Best dense similarity ({top_dense:.3f}) is below threshold "
                        f"({self.settings.min_dense_score:.3f})."
                    ),
                )
            if strategy == "bm25" and weak_bm25:
                return RetrievalOutput(
                    evidence=[],
                    diagnostics=[],
                    retrieval_latency_ms=retrieval_latency_ms,
                    rerank_latency_ms=rerank_latency_ms,
                    insufficient_evidence=True,
                    abstention_reason=(
                        f"Best BM25 score ({top_bm25:.3f}) is below threshold "
                        f"({self.settings.min_bm25_score:.3f})."
                    ),
                )
            if strategy == "hybrid":
                strong_bm25 = top_bm25 >= self.settings.min_bm25_score * 2.0
                strong_dense = top_dense >= min(0.95, self.settings.min_dense_score + 0.14)
                if (
                    top_rrf < self.settings.min_rrf_threshold
                    or (weak_dense and not strong_bm25)
                    or (weak_bm25 and not strong_dense)
                ):
                    return RetrievalOutput(
                        evidence=[],
                        diagnostics=[],
                        retrieval_latency_ms=retrieval_latency_ms,
                        rerank_latency_ms=rerank_latency_ms,
                        insufficient_evidence=True,
                        abstention_reason=(
                            f"Retrieved matches are too weak (top_dense={top_dense:.3f}, "
                            f"top_bm25={top_bm25:.3f}, top_rrf={top_rrf:.4f})."
                        ),
                    )

        # Deduplicate near-identical chunks and apply per-source diversity caps without forcing weak docs.
        selected_evidence: list[EvidenceItem] = []
        diagnostics: list[RetrievalDiagnostics] = []
        selected_token_sets: list[set[str]] = []
        per_source_counts: dict[str, int] = {}
        used_tokens = 0

        for doc_idx in ordered_indices:
            if len(selected_evidence) >= limit:
                break
            chunk = index.chunks[doc_idx]

            # Skip candidates individually weak when using hybrid threshold.
            if apply_threshold and strategy == "hybrid":
                d_ok = dense_scores.get(doc_idx, -1.0) >= self.settings.min_dense_score
                b_ok = bm25_scores.get(doc_idx, 0.0) >= self.settings.min_bm25_score
                if not d_ok and not b_ok:
                    continue

            if apply_diversity:
                src_count = per_source_counts.get(chunk.document_id, 0)
                if src_count >= self.settings.max_chunks_per_source:
                    continue

            tok_set = set(_WORD_RE.findall(chunk.text.lower()))
            if any(
                _jaccard(tok_set, prev) >= self.settings.near_dup_jaccard_threshold
                for prev in selected_token_sets
            ):
                continue

            if selected_evidence and (used_tokens + chunk.token_count > token_budget):
                continue

            evidence_id = f"E{len(selected_evidence) + 1}"
            item = EvidenceItem(
                evidence_id=evidence_id,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                text=chunk.text,
                token_count=chunk.token_count,
                is_web=False,
                provenance=chunk.provenance,
                dense_rank=dense_ranks.get(doc_idx),
                dense_score=dense_scores.get(doc_idx),
                bm25_rank=bm25_ranks.get(doc_idx),
                bm25_score=bm25_scores.get(doc_idx),
                rrf_score=rrf_scores.get(doc_idx),
                rerank_score=rerank_scores.get(doc_idx),
            )
            selected_evidence.append(item)
            diagnostics.append(
                RetrievalDiagnostics(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    dense_rank=dense_ranks.get(doc_idx),
                    dense_score=dense_scores.get(doc_idx),
                    bm25_rank=bm25_ranks.get(doc_idx),
                    bm25_score=bm25_scores.get(doc_idx),
                    rrf_score=rrf_scores[doc_idx],
                    rerank_score=rerank_scores.get(doc_idx),
                    provenance=chunk.provenance,
                )
            )
            selected_token_sets.append(tok_set)
            per_source_counts[chunk.document_id] = per_source_counts.get(chunk.document_id, 0) + 1
            used_tokens += chunk.token_count

        if not selected_evidence:
            return RetrievalOutput(
                evidence=[],
                diagnostics=[],
                retrieval_latency_ms=retrieval_latency_ms,
                rerank_latency_ms=rerank_latency_ms,
                insufficient_evidence=True,
                abstention_reason="No evidence chunks met relevance and budget criteria.",
            )

        return RetrievalOutput(
            evidence=selected_evidence,
            diagnostics=diagnostics,
            retrieval_latency_ms=retrieval_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
            insufficient_evidence=False,
            abstention_reason=None,
        )
