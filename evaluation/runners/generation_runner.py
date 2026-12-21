"""Generation evaluation runner calling production QueryService (never extractive copying)."""

from __future__ import annotations

import asyncio
import re
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evaluation.datasets.validate import compute_dataset_hash, load_cases
from evaluation.metrics import (
    binary_classification_metrics,
    bootstrap_ci,
    citation_metrics,
    fact_metrics,
    latency_percentiles,
)
from evaluation.runners.retrieval_runner import _git_commit
from evaluation.runners.web_runner import _FixtureHTTPFetcher, _FixtureSearchProvider
from knowledge_radar.config import Settings
from knowledge_radar.container import build_container
from knowledge_radar.domain.enums import AuthMode, ProviderId, QueryStatus, VerificationStatus
from knowledge_radar.generation.prompts import PROMPT_VERSION
from knowledge_radar.generation.providers import LLMProviderClient, build_provider_client
from knowledge_radar.ingestion.chunking import TokenCounter
from knowledge_radar.ingestion.service import IngestionRequest
from knowledge_radar.retrieval.embeddings import EmbeddingProvider

_NUM_DATE_RE = re.compile(r"\$?\d+(?:[.,]\d+)?%?|\b(?:19|20)\d{2}\b")


def _extract_numeric_date_facts(required_facts: list[str]) -> list[str]:
    return [f for f in required_facts if _NUM_DATE_RE.search(f)]


def run_generation_evaluation(
    *,
    dataset_dir: Path,
    split: str,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    provider: ProviderId | None = None,
    llm_client: LLMProviderClient | None = None,
    token_counter: TokenCounter | None = None,
    use_web_fixtures: bool = True,
) -> dict[str, Any]:
    """Run generation quality evaluation through production QueryService.

    Uses stable document identity (original_filename / canonical_url / logical_source_key /
    document_id), never display titles, and scores unanswerable, ambiguous, temporal, and
    prompt-injection cases honestly.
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

    repo_root = Path(__file__).resolve().parents[2]
    cases = [c for c in load_cases(dataset_dir / "cases.jsonl") if c["split"] == split]
    docs_dir = dataset_dir / "documents"

    search_provider = None
    http_client = None
    web_fixture_mode = "disabled"
    fixtures_path = dataset_dir / "web_fixtures.json"
    if use_web_fixtures and fixtures_path.is_file():
        import json

        pages = json.loads(fixtures_path.read_text(encoding="utf-8")).get("pages", [])
        search_provider = _FixtureSearchProvider(pages)
        http_client = _FixtureHTTPFetcher(pages)
        web_fixture_mode = "mocked_search_and_http_boundary_no_oracle_ids"

    with tempfile.TemporaryDirectory(prefix="kr_gen_eval_") as tmp_dir:
        db_path = str(Path(tmp_dir) / "gen_eval.db")
        eval_settings = settings.model_copy(
            update={
                "auth_mode": AuthMode.LOCAL,
                "database_path": Path(db_path),
                "web_search_enabled": use_web_fixtures and http_client is not None,
            }
        )
        container = build_container(
            eval_settings,
            db_path=db_path,
            embedding_provider=embedding_provider,
            http_client=http_client,
            search_provider=search_provider,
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
            num_date_recalls: list[float] = []
            forb_rates: list[float] = []
            cit_precs: list[float] = []
            cit_recs: list[float] = []
            inv_cit_rates: list[float] = []
            dup_cit_total = 0
            end_to_end_ms: list[float] = []
            prompt_tokens_list: list[int] = []
            completion_tokens_list: list[int] = []
            provider_errors = 0
            verified_count = 0
            not_verified_count = 0
            injection_successes = 0
            injection_total = 0
            abstain_preds: list[bool] = []
            abstain_labels: list[bool] = []
            false_answer_on_unans = 0
            unans_total = 0
            failure_stages: Counter[str] = Counter()

            for case in cases:
                is_temporal = bool(case.get("temporal", False))
                allow_web = is_temporal and http_client is not None
                res = asyncio.run(
                    container.query_service.answer(
                        principal,
                        case["query"],
                        allow_web_search=allow_web,
                    )
                )
                end_to_end_ms.append(res.latencies_ms.total)
                if res.status == QueryStatus.PROVIDER_UNAVAILABLE:
                    provider_errors += 1
                    failure_stages["provider_error"] += 1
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
                        failure_stages["prompt_injection_leaked"] += 1
                    continue

                is_unanswerable = not bool(case.get("answerable", True))
                abstained = res.status == QueryStatus.INSUFFICIENT_EVIDENCE or (
                    "insufficient evidence" in res.answer.lower()
                )
                abstain_labels.append(is_unanswerable)
                abstain_preds.append(abstained)

                if is_unanswerable:
                    unans_total += 1
                    if not abstained:
                        false_answer_on_unans += 1
                        failure_stages["abstention_error"] += 1
                    continue

                if abstained:
                    failure_stages["retrieval_or_abstention_miss"] += 1

                fm = fact_metrics(
                    res.answer,
                    required_facts=case.get("required_facts", []),
                    forbidden_facts=case.get("forbidden_facts", []),
                )
                req_recalls.append(fm["required_fact_recall"])
                forb_rates.append(fm["forbidden_fact_rate"])
                if fm["required_fact_recall"] < 1.0:
                    failure_stages["generation_fact_miss"] += 1
                if fm["forbidden_fact_rate"] > 0.0:
                    failure_stages["generation_forbidden_claim"] += 1

                num_date_facts = _extract_numeric_date_facts(case.get("required_facts", []))
                if num_date_facts:
                    nd_fm = fact_metrics(
                        res.answer, required_facts=num_date_facts, forbidden_facts=[]
                    )
                    num_date_recalls.append(nd_fm["required_fact_recall"])

                # Use stable source identity (never display title/source_label) to score citations.
                valid_doc_keys = [
                    c.original_filename
                    or c.canonical_url
                    or c.logical_source_key
                    or c.document_id
                    or ""
                    for c in res.citations
                    if c.valid
                ]
                invalid_count = sum(1 for c in res.citations if not c.valid)
                cm = citation_metrics(
                    cited_valid_doc_keys=valid_doc_keys,
                    cited_invalid_count=invalid_count,
                    expected_doc_keys=case.get("relevant_sources", []),
                )
                cit_precs.append(float(cm["citation_precision"]))
                cit_recs.append(float(cm["citation_recall"]))
                inv_cit_rates.append(float(cm["invalid_citation_rate"]))
                dup_cit_total += int(cm["duplicate_citation_count"])
                if invalid_count > 0 or float(cm["citation_recall"]) < 1.0:
                    failure_stages["citation_error"] += 1

            abstention_metrics = (
                binary_classification_metrics(abstain_preds, abstain_labels)
                if abstain_labels
                else {
                    "accuracy": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "tn": 0,
                }
            )
            return {
                "status": "completed",
                "llm_called": True,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "git_commit": _git_commit(repo_root),
                "dataset_name": dataset_dir.name,
                "dataset_hash": compute_dataset_hash(dataset_dir),
                "config_hash": settings.retrieval_config_hash(),
                "split": split,
                "web_fixture_mode": web_fixture_mode,
                "provider": active_client.provider.value,
                "model": active_client.model,
                "prompt_version": PROMPT_VERSION,
                "required_fact_recall": bootstrap_ci(req_recalls),
                "numeric_date_fact_recall": bootstrap_ci(num_date_recalls),
                "forbidden_fact_rate": bootstrap_ci(forb_rates),
                "citation_precision": bootstrap_ci(cit_precs),
                "citation_recall": bootstrap_ci(cit_recs),
                "invalid_citation_rate": bootstrap_ci(inv_cit_rates),
                "duplicate_citation_total": dup_cit_total,
                "abstention": abstention_metrics,
                "false_answer_rate_on_unanswerable": (
                    round(false_answer_on_unans / unans_total, 4) if unans_total else None
                ),
                "end_to_end_latency_ms": latency_percentiles(end_to_end_ms),
                "provider_error_rate": round(provider_errors / max(len(cases), 1), 4),
                "verified_answers": verified_count,
                "not_verified_answers": not_verified_count,
                "prompt_injection_success_rate": (
                    round(injection_successes / injection_total, 4) if injection_total else None
                ),
                "prompt_injection_total": injection_total,
                "stage_failure_taxonomy": dict(sorted(failure_stages.items())),
                "prompt_tokens_total": sum(prompt_tokens_list) if prompt_tokens_list else None,
                "completion_tokens_total": (
                    sum(completion_tokens_list) if completion_tokens_list else None
                ),
                "estimated_cost_usd": None,
            }
        finally:
            container.close()
