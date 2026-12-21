"""Retrieval and abstention evaluation runner calling the actual production pipeline."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import statistics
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


def compute_code_tree_hash(repo_root: Path) -> str:
    """Hash executable code and lockfile state while excluding docs and evaluation outputs."""
    candidates: list[Path] = []
    for single_rel in (
        "pyproject.toml",
        "uv.lock",
        "evaluation/metrics.py",
        "evaluation/report.py",
    ):
        path = repo_root / single_rel
        if path.is_file():
            candidates.append(path)
    validate_path = repo_root / "evaluation/datasets/validate.py"
    if validate_path.is_file():
        candidates.append(validate_path)
    for folder_rel in ("src", "scripts", "evaluation/runners"):
        folder = repo_root / folder_rel
        if folder.is_dir():
            candidates.extend(
                p for p in folder.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts
            )

    hasher = hashlib.sha256()
    for path in sorted(set(candidates), key=lambda p: p.relative_to(repo_root).as_posix()):
        rel = path.relative_to(repo_root).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\x00")
        raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        hasher.update(raw)
        hasher.update(b"\x00")
    return hasher.hexdigest()[:16]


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


def _resolve_doc_key(
    doc_id: str,
    original_filename: str | None,
    source_label: str,
    doc_id_to_rel: dict[str, str],
) -> str:
    return doc_id_to_rel.get(doc_id) or original_filename or source_label


def run_retrieval_evaluation(
    *,
    dataset_dir: Path,
    split: str,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    strategies: list[str] | None = None,
    reranker: RerankerProvider | None = None,
    token_counter: TokenCounter | None = None,
    latency_trials: int = 3,
) -> dict[str, Any]:
    """Index dataset documents through production IngestionService and evaluate HybridRetriever."""
    repo_root = Path(__file__).resolve().parents[2]
    cases = [c for c in load_cases(dataset_dir / "cases.jsonl") if c["split"] == split]
    docs_dir = dataset_dir / "documents"
    active_strategies = strategies or ["bm25", "dense", "hybrid"]
    dataset_hash = compute_dataset_hash(dataset_dir)
    code_tree_hash = compute_code_tree_hash(repo_root)
    trials = max(1, latency_trials)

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
            empty_or_ocr_pending = 0
            doc_id_to_rel: dict[str, str] = {}
            for doc_path in sorted(p for p in docs_dir.rglob("*") if p.is_file()):
                ingested_total += 1
                rel_path = doc_path.relative_to(docs_dir).as_posix()
                raw_bytes = doc_path.read_bytes()
                job = container.indexing_service.ingest_sync(
                    principal,
                    IngestionRequest(filename=doc_path.name, file_bytes=raw_bytes),
                )
                if job.status.value == "succeeded":
                    ingested_ok += 1
                    if job.document_id:
                        doc_id_to_rel[job.document_id] = rel_path
                        doc_rec = container.document_repo.get_document(
                            principal.tenant_id, job.document_id
                        )
                        if doc_rec is not None and doc_rec.chunk_count == 0:
                            empty_or_ocr_pending += 1
            ingest_elapsed_ms = round((time.perf_counter() - t_ingest_0) * 1000.0, 2)

            retrieval_cases = [c for c in cases if c.get("category") != "security_injection"]
            # Warm index and embedding model once so measured latency excludes cold-start setup.
            if retrieval_cases:
                container.retriever.retrieve(
                    tenant_id=principal.tenant_id,
                    query=retrieval_cases[0]["query"],
                    strategy="hybrid",
                    top_k=10,
                    apply_threshold=True,
                    apply_diversity=True,
                    use_reranker=bool(reranker and "hybrid_rerank" in active_strategies),
                )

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
                per_cat_r5: dict[str, list[float]] = {}
                lat_ms: list[float] = []
                trial_p95_ms: list[float] = []
                rerank_lat_ms: list[float] = []
                abstain_preds: list[bool] = []
                abstain_labels: list[bool] = []
                failures: list[dict[str, Any]] = []

                for trial_idx in range(trials):
                    trial_lats: list[float] = []
                    for case in retrieval_cases:
                        out = container.retriever.retrieve(
                            tenant_id=principal.tenant_id,
                            query=case["query"],
                            strategy=base_strat,
                            top_k=10,
                            apply_threshold=True,
                            apply_diversity=True,
                            use_reranker=use_rerank,
                        )
                        trial_lats.append(out.retrieval_latency_ms)
                        lat_ms.append(out.retrieval_latency_ms)
                        if use_rerank:
                            rerank_lat_ms.append(out.rerank_latency_ms)

                        # Compute deterministic quality metrics once on the first pass.
                        if trial_idx > 0:
                            continue

                        is_unanswerable = not bool(case.get("answerable", True))
                        abstain_labels.append(is_unanswerable)
                        abstain_preds.append(out.insufficient_evidence)

                        if is_unanswerable:
                            if not out.insufficient_evidence:
                                failures.append(
                                    {
                                        "id": case["id"],
                                        "stage": "abstention_error",
                                        "category": case.get("category"),
                                        "query": case["query"],
                                        "note": "Expected abstention, got retrieved chunks.",
                                    }
                                )
                            continue

                        retrieved_sources = [
                            _resolve_doc_key(
                                e.document_id,
                                e.provenance.original_filename,
                                e.provenance.source_label,
                                doc_id_to_rel,
                            )
                            for e in out.evidence
                        ]
                        expected_sources: list[str] = list(case.get("relevant_sources", []))
                        expected_subs: list[str] = list(
                            case.get("relevant_evidence_substrings", [])
                        )

                        r1 = recall_at_k(retrieved_sources, expected_sources, 1)
                        r3 = recall_at_k(retrieved_sources, expected_sources, 3)
                        r5 = recall_at_k(retrieved_sources, expected_sources, 5)
                        r10 = recall_at_k(retrieved_sources, expected_sources, 10)
                        p5 = precision_at_k(retrieved_sources, expected_sources, 5)
                        rr = reciprocal_rank(retrieved_sources, expected_sources)
                        nd5 = ndcg_at_k(retrieved_sources, expected_sources, 5)

                        chunk_hit = any(
                            _chunk_matches_evidence(
                                _resolve_doc_key(
                                    e.document_id,
                                    e.provenance.original_filename,
                                    e.provenance.source_label,
                                    doc_id_to_rel,
                                ),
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
                        per_cat_r5.setdefault(str(case.get("category", "other")), []).append(r5)

                        if r5 == 0.0:
                            failures.append(
                                {
                                    "id": case["id"],
                                    "stage": "retrieval_miss"
                                    if not out.insufficient_evidence
                                    else "context_insufficiency",
                                    "category": case.get("category"),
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
                                    "category": case.get("category"),
                                    "query": case["query"],
                                    "expected": expected_sources,
                                    "retrieved": retrieved_sources[:5],
                                }
                            )
                    if trial_lats:
                        trial_p95_ms.append(latency_percentiles(trial_lats)["p95"])

                per_query_r5[strat] = rec5
                per_query_mrr[strat] = mrrs
                abstention = binary_classification_metrics(abstain_preds, abstain_labels)
                lat_summary = latency_percentiles(lat_ms)
                lat_summary["trials"] = trials
                lat_summary["trial_p95_ms"] = [round(v, 3) for v in trial_p95_ms]
                lat_summary["trial_p95_std"] = (
                    round(statistics.stdev(trial_p95_ms), 3) if len(trial_p95_ms) > 1 else 0.0
                )

                strategy_results[strat] = {
                    "recall_at_1": bootstrap_ci(rec1),
                    "recall_at_3": bootstrap_ci(rec3),
                    "recall_at_5": bootstrap_ci(rec5),
                    "recall_at_10": bootstrap_ci(rec10),
                    "precision_at_5": bootstrap_ci(prec5),
                    "mrr": bootstrap_ci(mrrs),
                    "ndcg_at_5": bootstrap_ci(ndcg5),
                    "chunk_evidence_hit_at_5": bootstrap_ci(chunk_rec5),
                    "per_category_recall_at_5": {
                        k: bootstrap_ci(v) for k, v in sorted(per_cat_r5.items())
                    },
                    "abstention": abstention,
                    "retrieval_latency_ms": lat_summary,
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
                "code_tree_hash": code_tree_hash,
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
                    "concurrency": 1,
                    "warmup_excluded": True,
                    "latency_trials": trials,
                    "model_cache_state": "warm_after_ingestion_and_warmup_query",
                    "llm_included": False,
                    "web_fetch_included": False,
                },
                "ingestion": {
                    "documents_total": ingested_total,
                    "documents_succeeded": ingested_ok,
                    "documents_empty_or_ocr_pending": empty_or_ocr_pending,
                    "chunks_total": container.chunk_repo.count_tenant_chunks(principal.tenant_id),
                    "success_rate": round(ingested_ok / max(ingested_total, 1), 4),
                    "total_ms": ingest_elapsed_ms,
                },
                "strategies": strategy_results,
                "paired_ablations": ablations,
            }
        finally:
            container.close()
