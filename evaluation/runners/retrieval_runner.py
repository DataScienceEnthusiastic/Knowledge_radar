"""Retrieval and abstention evaluation runner calling the actual production pipeline."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evaluation.datasets.validate import compute_dataset_hash, load_cases
from evaluation.metrics import (
    binary_classification_metrics,
    bootstrap_ci,
    latency_percentiles,
    ndcg_at_k,
    paired_bootstrap_diff,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from knowledge_radar.config import Settings
from knowledge_radar.container import build_container
from knowledge_radar.domain.enums import AuthMode
from knowledge_radar.ingestion.chunking import TokenCounter
from knowledge_radar.ingestion.service import IngestionRequest
from knowledge_radar.retrieval.embeddings import EmbeddingProvider
from knowledge_radar.retrieval.reranker import RerankerProvider

EVAL_TENANT_PRINCIPAL_ID = "eval-runner"
EVAL_TENANT_ID = "eval-tenant"


def _git_commit(repo_root: Path) -> str:
    git_bin = shutil.which("git")
    if not git_bin:
        return "unknown"
    try:
        proc = subprocess.run(  # noqa: S603
            [git_bin, "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def _chunk_matches_evidence(
    chunk_source: str | None,
    chunk_text: str,
    expected_sources: list[str],
    expected_substrings: list[str],
) -> bool:
    if chunk_source not in set(expected_sources):
        return False
    if not expected_substrings:
        return True
    lowered = chunk_text.lower()
    return any(sub.lower() in lowered for sub in expected_substrings)


def run_retrieval_evaluation(
    *,
    dataset_dir: Path,
    split: str,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    strategies: list[str] | None = None,
    reranker: RerankerProvider | None = None,
    token_counter: TokenCounter | None = None,
) -> dict[str, Any]:
    """Index dataset documents through production IngestionService and evaluate HybridRetriever."""
    repo_root = Path(__file__).resolve().parents[2]
    cases = [c for c in load_cases(dataset_dir / "cases.jsonl") if c["split"] == split]
    docs_dir = dataset_dir / "documents"
    active_strategies = strategies or ["bm25", "dense", "hybrid"]
    dataset_hash = compute_dataset_hash(dataset_dir)

    with tempfile.TemporaryDirectory(prefix="kr_eval_") as tmp_dir:
        db_path = str(Path(tmp_dir) / "eval.db")
        eval_settings = settings.model_copy(
            update={"auth_mode": AuthMode.LOCAL, "database_path": Path(db_path)}
        )
        container = build_container(
            eval_settings,
            db_path=db_path,
            embedding_provider=embedding_provider,
            reranker=reranker,
            token_counter=token_counter,
        )
        try:
            principal = container.authenticator.local_principal().model_copy(
                update={"principal_id": EVAL_TENANT_PRINCIPAL_ID, "tenant_id": EVAL_TENANT_ID}
            )

            t_ingest_0 = time.perf_counter()
            ingested_ok = 0
            ingested_total = 0
            for doc_path in sorted(p for p in docs_dir.iterdir() if p.is_file()):
                ingested_total += 1
                raw_bytes = doc_path.read_bytes()
                job = container.indexing_service.ingest_sync(
                    principal,
                    IngestionRequest(filename=doc_path.name, file_bytes=raw_bytes),
                )
                if job.status.value == "succeeded":
                    ingested_ok += 1
            ingest_elapsed_ms = round((time.perf_counter() - t_ingest_0) * 1000.0, 2)

            strategy_results: dict[str, Any] = {}
            per_query_r5: dict[str, list[float]] = {}
            per_query_mrr: dict[str, list[float]] = {}

            for strat in active_strategies:
                use_rerank = strat == "hybrid_rerank"
                base_strat = "hybrid" if use_rerank else strat

                rec1: list[float] = []
                rec3: list[float] = []
                rec5: list[float] = []
                rec10: list[float] = []
                prec5: list[float] = []
                mrrs: list[float] = []
                ndcg5: list[float] = []
                chunk_rec5: list[float] = []
                lat_ms: list[float] = []
                rerank_lat_ms: list[float] = []
                abstain_preds: list[bool] = []
                abstain_labels: list[bool] = []
                failures: list[dict[str, Any]] = []

                for case in cases:
                    if case.get("category") in ("security_injection",):
                        continue
                    out = container.retriever.retrieve(
                        tenant_id=principal.tenant_id,
                        query=case["query"],
                        strategy=base_strat,
                        top_k=10,
                        apply_threshold=True,
                        apply_diversity=True,
                        use_reranker=use_rerank,
                    )
                    lat_ms.append(out.retrieval_latency_ms)
                    if use_rerank:
                        rerank_lat_ms.append(out.rerank_latency_ms)

                    is_unanswerable = not bool(case.get("answerable", True))
                    abstain_labels.append(is_unanswerable)
                    abstain_preds.append(out.insufficient_evidence)

                    if is_unanswerable:
                        if not out.insufficient_evidence:
                            failures.append(
                                {
                                    "id": case["id"],
                                    "stage": "abstention_error",
                                    "query": case["query"],
                                    "note": "Expected abstention, got retrieved chunks.",
                                }
                            )
                        continue

                    retrieved_sources = [
                        e.provenance.original_filename or e.provenance.source_label
                        for e in out.evidence
                    ]
                    expected_sources: list[str] = list(case.get("relevant_sources", []))
                    expected_subs: list[str] = list(case.get("relevant_evidence_substrings", []))

                    r1 = recall_at_k(retrieved_sources, expected_sources, 1)
                    r3 = recall_at_k(retrieved_sources, expected_sources, 3)
                    r5 = recall_at_k(retrieved_sources, expected_sources, 5)
                    r10 = recall_at_k(retrieved_sources, expected_sources, 10)
                    p5 = precision_at_k(retrieved_sources, expected_sources, 5)
                    rr = reciprocal_rank(retrieved_sources, expected_sources)
                    nd5 = ndcg_at_k(retrieved_sources, expected_sources, 5)

                    chunk_hit = any(
                        _chunk_matches_evidence(
                            e.provenance.original_filename or e.provenance.source_label,
                            e.text,
                            expected_sources,
                            expected_subs,
                        )
                        for e in out.evidence[:5]
                    )

                    rec1.append(r1)
                    rec3.append(r3)
                    rec5.append(r5)
                    rec10.append(r10)
                    prec5.append(p5)
                    mrrs.append(rr)
                    ndcg5.append(nd5)
                    chunk_rec5.append(1.0 if chunk_hit else 0.0)

                    if r5 == 0.0:
                        failures.append(
                            {
                                "id": case["id"],
                                "stage": "retrieval_miss"
                                if not out.insufficient_evidence
                                else "context_insufficiency",
                                "query": case["query"],
                                "expected": expected_sources,
                                "retrieved": retrieved_sources[:5],
                            }
                        )
                    elif r1 == 0.0:
                        failures.append(
                            {
                                "id": case["id"],
                                "stage": "ranking",
                                "query": case["query"],
                                "expected": expected_sources,
                                "retrieved": retrieved_sources[:5],
                            }
                        )

                per_query_r5[strat] = rec5
                per_query_mrr[strat] = mrrs
                abstention = binary_classification_metrics(abstain_preds, abstain_labels)
                strategy_results[strat] = {
                    "recall_at_1": bootstrap_ci(rec1),
                    "recall_at_3": bootstrap_ci(rec3),
                    "recall_at_5": bootstrap_ci(rec5),
                    "recall_at_10": bootstrap_ci(rec10),
                    "precision_at_5": bootstrap_ci(prec5),
                    "mrr": bootstrap_ci(mrrs),
                    "ndcg_at_5": bootstrap_ci(ndcg5),
                    "chunk_evidence_hit_at_5": bootstrap_ci(chunk_rec5),
                    "abstention": abstention,
                    "retrieval_latency_ms": latency_percentiles(lat_ms),
                    "rerank_latency_ms": latency_percentiles(rerank_lat_ms) if use_rerank else None,
                    "failure_count": len(failures),
                    "failures_sample": failures[:10],
                }

            ablations: dict[str, Any] = {}
            if "bm25" in per_query_r5 and "hybrid" in per_query_r5:
                ablations["hybrid_vs_bm25_recall5"] = paired_bootstrap_diff(
                    per_query_r5["bm25"], per_query_r5["hybrid"]
                )
                ablations["hybrid_vs_bm25_mrr"] = paired_bootstrap_diff(
                    per_query_mrr["bm25"], per_query_mrr["hybrid"]
                )
            if "dense" in per_query_r5 and "hybrid" in per_query_r5:
                ablations["hybrid_vs_dense_recall5"] = paired_bootstrap_diff(
                    per_query_r5["dense"], per_query_r5["hybrid"]
                )
                ablations["hybrid_vs_dense_mrr"] = paired_bootstrap_diff(
                    per_query_mrr["dense"], per_query_mrr["hybrid"]
                )
            if "hybrid" in per_query_r5 and "hybrid_rerank" in per_query_r5:
                ablations["rerank_vs_hybrid_recall5"] = paired_bootstrap_diff(
                    per_query_r5["hybrid"], per_query_r5["hybrid_rerank"]
                )
                ablations["rerank_vs_hybrid_mrr"] = paired_bootstrap_diff(
                    per_query_mrr["hybrid"], per_query_mrr["hybrid_rerank"]
                )

            return {
                "run_type": "retrieval_ablation",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "git_commit": _git_commit(repo_root),
                "dataset_name": dataset_dir.name,
                "dataset_hash": dataset_hash,
                "split": split,
                "config_hash": settings.retrieval_config_hash(),
                "embedding_model": embedding_provider.model_name,
                "embedding_version": embedding_provider.model_version,
                "reranker_model": reranker.model_name if reranker else None,
                "llm_called": False,
                "environment": {
                    "platform": platform.platform(),
                    "python_version": sys.version.split()[0],
                    "processor": platform.processor() or "unknown",
                    "cpu_count": os.cpu_count(),
                    "model_cache_state": "warm_after_ingestion",
                    "llm_included": False,
                    "web_fetch_included": False,
                },
                "ingestion": {
                    "documents_total": ingested_total,
                    "documents_succeeded": ingested_ok,
                    "chunks_total": container.chunk_repo.count_tenant_chunks(principal.tenant_id),
                    "success_rate": round(ingested_ok / max(ingested_total, 1), 4),
                    "total_ms": ingest_elapsed_ms,
                },
                "strategies": strategy_results,
                "paired_ablations": ablations,
            }
        finally:
            container.close()
