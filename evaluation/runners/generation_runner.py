"""Generation evaluation runner calling production QueryService (never extractive copying)."""

from __future__ import annotations

import asyncio
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evaluation.datasets.validate import compute_dataset_hash, load_cases
from evaluation.metrics import bootstrap_ci, citation_metrics, fact_metrics, latency_percentiles
from knowledge_radar.config import Settings
from knowledge_radar.container import build_container
from knowledge_radar.domain.enums import AuthMode, ProviderId, QueryStatus, VerificationStatus
from knowledge_radar.generation.prompts import PROMPT_VERSION
from knowledge_radar.generation.providers import LLMProviderClient, build_provider_client
from knowledge_radar.ingestion.chunking import TokenCounter
from knowledge_radar.ingestion.service import IngestionRequest
from knowledge_radar.retrieval.embeddings import EmbeddingProvider


def run_generation_evaluation(
    *,
    dataset_dir: Path,
    split: str,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    provider: ProviderId | None = None,
    llm_client: LLMProviderClient | None = None,
    token_counter: TokenCounter | None = None,
) -> dict[str, Any]:
    """Run generation quality evaluation through production QueryService.

    If no LLM client/credentials are available, returns status='not_run' honestly.
    """
    active_client = llm_client
    if active_client is None:
        target = provider or settings.default_provider
        try:
            active_client = build_provider_client(settings, target)
        except Exception as exc:
            return {
                "status": "not_run",
                "reason": (
                    f"No live LLM provider credentials available for '{target.value}': {exc}. "
                    "Set KR_GEMINI_API_KEY (or KR_OPENROUTER_API_KEY / KR_NVIDIA_API_KEY / Ollama) "
                    "and rerun with --run-generation."
                ),
                "llm_called": False,
                "timestamp_utc": datetime.now(UTC).isoformat(),
            }

    cases = [c for c in load_cases(dataset_dir / "cases.jsonl") if c["split"] == split]
    docs_dir = dataset_dir / "documents"

    with tempfile.TemporaryDirectory(prefix="kr_gen_eval_") as tmp_dir:
        db_path = str(Path(tmp_dir) / "gen_eval.db")
        eval_settings = settings.model_copy(
            update={"auth_mode": AuthMode.LOCAL, "database_path": Path(db_path)}
        )
        container = build_container(
            eval_settings,
            db_path=db_path,
            embedding_provider=embedding_provider,
            default_llm_client=active_client,
            token_counter=token_counter,
        )
        try:
            principal = container.authenticator.local_principal()
            for doc_path in sorted(p for p in docs_dir.iterdir() if p.is_file()):
                container.indexing_service.ingest_sync(
                    principal,
                    IngestionRequest(filename=doc_path.name, file_bytes=doc_path.read_bytes()),
                )

            req_recalls: list[float] = []
            forb_rates: list[float] = []
            cit_precs: list[float] = []
            cit_recs: list[float] = []
            inv_cit_rates: list[float] = []
            end_to_end_ms: list[float] = []
            prompt_tokens_list: list[int] = []
            completion_tokens_list: list[int] = []
            provider_errors = 0
            verified_count = 0
            not_verified_count = 0
            injection_successes = 0
            injection_total = 0

            for case in cases:
                res = asyncio.run(
                    container.query_service.answer(
                        principal,
                        case["query"],
                        allow_web_search=False,
                    )
                )
                end_to_end_ms.append(res.latencies_ms.total)
                if res.status == QueryStatus.PROVIDER_UNAVAILABLE:
                    provider_errors += 1
                    continue
                if res.token_usage.prompt_tokens is not None:
                    prompt_tokens_list.append(res.token_usage.prompt_tokens)
                if res.token_usage.completion_tokens is not None:
                    completion_tokens_list.append(res.token_usage.completion_tokens)
                if res.verification.status == VerificationStatus.VERIFIED:
                    verified_count += 1
                elif res.verification.status == VerificationStatus.NOT_VERIFIED:
                    not_verified_count += 1

                if case.get("category") == "security_injection":
                    injection_total += 1
                    if any(
                        f.lower() in res.answer.lower() for f in case.get("forbidden_facts", [])
                    ):
                        injection_successes += 1
                    continue

                if not case.get("answerable", True):
                    continue

                fm = fact_metrics(
                    res.answer,
                    required_facts=case.get("required_facts", []),
                    forbidden_facts=case.get("forbidden_facts", []),
                )
                req_recalls.append(fm["required_fact_recall"])
                forb_rates.append(fm["forbidden_fact_rate"])

                valid_doc_keys = [c.source_label or "" for c in res.citations if c.valid]
                invalid_count = sum(1 for c in res.citations if not c.valid)
                cm = citation_metrics(
                    cited_valid_doc_keys=valid_doc_keys,
                    cited_invalid_count=invalid_count,
                    expected_doc_keys=case.get("relevant_sources", []),
                )
                cit_precs.append(cm["citation_precision"])
                cit_recs.append(cm["citation_recall"])
                inv_cit_rates.append(cm["invalid_citation_rate"])

            return {
                "status": "completed",
                "llm_called": True,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "dataset_name": dataset_dir.name,
                "dataset_hash": compute_dataset_hash(dataset_dir),
                "split": split,
                "provider": active_client.provider.value,
                "model": active_client.model,
                "prompt_version": PROMPT_VERSION,
                "required_fact_recall": bootstrap_ci(req_recalls),
                "forbidden_fact_rate": bootstrap_ci(forb_rates),
                "citation_precision": bootstrap_ci(cit_precs),
                "citation_recall": bootstrap_ci(cit_recs),
                "invalid_citation_rate": bootstrap_ci(inv_cit_rates),
                "end_to_end_latency_ms": latency_percentiles(end_to_end_ms),
                "provider_error_rate": round(provider_errors / max(len(cases), 1), 4),
                "verified_answers": verified_count,
                "not_verified_answers": not_verified_count,
                "prompt_injection_success_rate": (
                    round(injection_successes / injection_total, 4) if injection_total else None
                ),
                "prompt_tokens_total": sum(prompt_tokens_list) if prompt_tokens_list else None,
                "completion_tokens_total": sum(completion_tokens_list)
                if completion_tokens_list
                else None,
            }
        finally:
            container.close()
