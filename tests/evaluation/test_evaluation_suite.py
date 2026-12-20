"""Evaluation subsystem tests: dataset validation, metric math, report guardrails, real FastEmbed smoke."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from evaluation.datasets.validate import validate_dataset
from evaluation.metrics import (
    binary_classification_metrics,
    citation_metrics,
    fact_metrics,
    ndcg_at_k,
    paired_bootstrap_diff,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from evaluation.report import generate_markdown_report
from evaluation.runners.generation_runner import run_generation_evaluation
from evaluation.runners.retrieval_runner import run_retrieval_evaluation
from evaluation.runners.web_runner import run_web_evaluation
from tests.helpers import (
    DeterministicTestEmbedder,
    FakeLLMClient,
    make_regex_token_counter,
)

from knowledge_radar.config import Settings
from knowledge_radar.retrieval.embeddings import FastEmbedProvider

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.evaluation
def test_datasets_valid_and_leak_free() -> None:
    for name in ("smoke_v1", "benchmark_v2"):
        res = validate_dataset(ROOT / "evaluation" / "datasets" / name)
        assert res["valid"], f"{name} invalid: {res['errors']}"


@pytest.mark.evaluation
def test_hand_calculated_metrics() -> None:
    retrieved = ["d2", "d1", "d4", "d3", "d5"]
    relevant = ["d1", "d3"]
    assert math.isclose(recall_at_k(retrieved, relevant, 5), 1.0)
    assert math.isclose(recall_at_k(retrieved, relevant, 2), 0.5)
    assert math.isclose(precision_at_k(retrieved, relevant, 5), 0.4)
    assert math.isclose(reciprocal_rank(retrieved, relevant), 0.5)
    expected_ndcg = (1.0 / math.log2(3) + 1.0 / math.log2(5)) / (
        1.0 / math.log2(2) + 1.0 / math.log2(3)
    )
    assert math.isclose(ndcg_at_k(retrieved, relevant, 5), expected_ndcg, rel_tol=1e-6)

    cls = binary_classification_metrics([True, False, True, False], [True, True, False, False])
    assert cls["precision"] == 0.5 and cls["recall"] == 0.5

    diff = paired_bootstrap_diff([0.2, 0.3, 0.2, 0.3], [0.8, 0.9, 0.8, 0.9])
    assert diff["significant"] is True and diff["mean_diff"] > 0.5

    cm = citation_metrics(
        cited_valid_doc_keys=["a.md"], cited_invalid_count=1, expected_doc_keys=["a.md", "b.md"]
    )
    assert cm["citation_precision"] == 0.5
    assert cm["citation_recall"] == 0.5
    assert cm["invalid_citation_rate"] == 0.5

    fm = fact_metrics(
        "Patch v2.4.1 resolved issue.",
        required_facts=["v2.4.1", "CVE-2025"],
        forbidden_facts=["CANARY"],
    )
    assert fm["required_fact_recall"] == 0.5
    assert fm["forbidden_fact_rate"] == 0.0


@pytest.mark.evaluation
def test_report_never_claims_llm_failure_without_llm_call() -> None:
    payload = {
        "timestamp_utc": "2026-12-20T00:00:00Z",
        "dataset_validation": {
            "manifest": {"dataset_type": "synthetic_smoke"},
            "counts": {"documents": 4, "cases": 6},
        },
        "retrieval": {
            "dataset_name": "smoke_v1",
            "split": "smoke",
            "llm_called": False,
            "strategies": {},
            "paired_ablations": {},
        },
        "web": {"status": "not_run", "reason": "skipped"},
        "generation": {"status": "not_run", "llm_called": False, "reason": "no key"},
    }
    report = generate_markdown_report(payload)
    assert "LLM_REASONING_FAILURE" not in report
    assert "not_run" in report


@pytest.mark.evaluation
def test_runners_use_production_pipeline_without_oracle_ids() -> None:
    settings = Settings(min_dense_score=0.25, min_bm25_score=1.5)
    smoke_dir = ROOT / "evaluation" / "datasets" / "smoke_v1"

    ret = run_retrieval_evaluation(
        dataset_dir=smoke_dir,
        split="smoke",
        settings=settings,
        embedding_provider=DeterministicTestEmbedder(dimension=64),
        strategies=["bm25", "dense", "hybrid"],
        token_counter=make_regex_token_counter(),
    )
    assert ret["llm_called"] is False
    assert ret["ingestion"]["success_rate"] == 1.0
    assert "hybrid" in ret["strategies"]

    web = run_web_evaluation(smoke_dir)
    assert web["status"] == "completed"
    assert web["fixture_mode"] == "mocked_search_and_http_boundary_no_oracle_ids"

    gen_no_key = run_generation_evaluation(
        dataset_dir=smoke_dir,
        split="smoke",
        settings=settings,
        embedding_provider=DeterministicTestEmbedder(dimension=64),
        token_counter=make_regex_token_counter(),
    )
    assert gen_no_key["status"] == "not_run"
    assert gen_no_key["llm_called"] is False

    gen_fake = run_generation_evaluation(
        dataset_dir=smoke_dir,
        split="smoke",
        settings=settings,
        embedding_provider=DeterministicTestEmbedder(dimension=64),
        llm_client=FakeLLMClient(reply="Election timeout is 150ms to 300ms [E1]."),
        token_counter=make_regex_token_counter(),
    )
    assert gen_fake["status"] == "completed"
    assert gen_fake["llm_called"] is True


@pytest.mark.slow
@pytest.mark.evaluation
def test_real_fastembed_semantic_paraphrase_retrieval() -> None:
    settings = Settings()
    smoke_dir = ROOT / "evaluation" / "datasets" / "smoke_v1"
    embedder = FastEmbedProvider(model_name=settings.embedding_model)
    ret = run_retrieval_evaluation(
        dataset_dir=smoke_dir,
        split="smoke",
        settings=settings,
        embedding_provider=embedder,
        strategies=["hybrid"],
    )
    assert ret["strategies"]["hybrid"]["recall_at_5"]["mean"] >= 0.8
