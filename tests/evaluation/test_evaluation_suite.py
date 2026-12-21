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
    for name in ("smoke_v1", "benchmark_v2", "benchmark_v3"):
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
        cited_valid_doc_keys=["a.md", "a.md"],
        cited_invalid_count=1,
        expected_doc_keys=["a.md", "b.md"],
    )
    assert cm["citation_precision"] == round(1 / 3, 4)
    assert cm["citation_recall"] == 0.5
    assert cm["invalid_citation_rate"] == round(1 / 3, 4)
    assert cm["duplicate_citation_count"] == 1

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
    assert "abstention" in gen_fake
    assert "stage_failure_taxonomy" in gen_fake


@pytest.mark.evaluation
def test_generation_citation_identity_when_title_differs_from_filename(tmp_path: Path) -> None:
    import json

    ds = tmp_path / "ds"
    docs = ds / "documents"
    docs.mkdir(parents=True)
    # Heading title ("Totally Different Display Heading") != filename ("alpha_policy.md").
    (docs / "alpha_policy.md").write_text(
        "# Totally Different Display Heading\n\nAlpha SLA response target is 25 minutes.\n",
        encoding="utf-8",
    )
    (ds / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_name": "cit_id_test",
                "version": "1.0.0",
                "dataset_type": "synthetic_smoke",
                "document_count": 1,
                "case_count": 1,
            }
        ),
        encoding="utf-8",
    )
    (ds / "cases.jsonl").write_text(
        json.dumps(
            {
                "id": "c1",
                "split": "smoke",
                "category": "factual",
                "query": "Alpha SLA response target minutes",
                "answerable": True,
                "temporal": False,
                "relevant_sources": ["alpha_policy.md"],
                "relevant_evidence_substrings": ["25 minutes"],
                "required_facts": ["25 minutes"],
                "forbidden_facts": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    settings = Settings(min_dense_score=0.1, min_bm25_score=0.5)
    res = run_generation_evaluation(
        dataset_dir=ds,
        split="smoke",
        settings=settings,
        embedding_provider=DeterministicTestEmbedder(dimension=64),
        llm_client=FakeLLMClient(reply="Alpha SLA response target is 25 minutes [E1]."),
        token_counter=make_regex_token_counter(),
    )
    assert res["citation_precision"]["mean"] == 1.0
    assert res["citation_recall"]["mean"] == 1.0


@pytest.mark.evaluation
def test_dataset_hash_is_platform_stable_across_crlf_and_lf(tmp_path: Path) -> None:
    from evaluation.datasets.validate import compute_dataset_hash

    lf_dir = tmp_path / "lf"
    crlf_dir = tmp_path / "crlf"
    lf_dir.mkdir()
    crlf_dir.mkdir()
    sample = "line one\nline two\nline three\n"
    (lf_dir / "doc.md").write_bytes(sample.encode("utf-8"))
    (crlf_dir / "doc.md").write_bytes(sample.replace("\n", "\r\n").encode("utf-8"))
    assert compute_dataset_hash(lf_dir) == compute_dataset_hash(crlf_dir)


@pytest.mark.evaluation
def test_evaluation_run_repository_and_readme_check(tmp_path: Path) -> None:
    import json

    from evaluation.report import check_readme_consistency

    from knowledge_radar.domain.models import EvaluationRunRecord
    from knowledge_radar.storage.database import Database
    from knowledge_radar.storage.repositories import EvaluationRunRepository

    db = Database(tmp_path / "eval_runs.db")
    repo = EvaluationRunRepository(db)
    repo.save(
        EvaluationRunRecord(
            run_id="eval_test_1",
            git_commit="abc1234",
            dataset_name="smoke_v1",
            dataset_version="1.0.0",
            dataset_hash="deadbeef00000000",
            split="smoke",
            config_hash="cafebabe00000000",
            summary_metrics={"hybrid_recall_at_5": 1.0},
        )
    )
    db.close()

    res_dir = tmp_path / "results"
    res_dir.mkdir()
    for name in (
        "smoke_v1_smoke_1.json",
        "benchmark_v2_validation_1.json",
        "benchmark_v2_test_1.json",
    ):
        (res_dir / name).write_text(
            json.dumps(
                {
                    "retrieval": {
                        "dataset_hash": "1111222233334444",
                        "config_hash": "aaaabbbbccccdddd",
                        "code_tree_hash": "9999888877776666",
                        "release_tree_hash": "5555444433332222",
                        "strategies": {
                            "hybrid": {
                                "recall_at_1": {"mean": 0.9000, "n": 10},
                                "recall_at_5": {"mean": 0.9500, "n": 10},
                                "mrr": {"mean": 0.9100, "n": 10},
                                "ndcg_at_5": {"mean": 0.9200, "n": 10},
                                "abstention": {"f1": 0.7500},
                                "retrieval_latency_ms": {
                                    "p50": 10.00,
                                    "p95": 15.00,
                                    "p99": 20.00,
                                    "trial_p95_std": 0.50,
                                },
                            }
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
    readme = tmp_path / "README.md"
    eval_doc = tmp_path / "docs" / "evaluation.md"
    eval_doc.parent.mkdir()
    readme.write_text("stale readme", encoding="utf-8")
    eval_doc.write_text("stale eval doc", encoding="utf-8")
    ok, errs = check_readme_consistency(readme, res_dir, eval_doc_path=eval_doc)
    assert (
        not ok and any("README" in e for e in errs) and any("docs/evaluation.md" in e for e in errs)
    )
    table = (
        "2.0.0-rc1 1111222233334444 aaaabbbbccccdddd 9999888877776666 5555444433332222 not_run\n"
        "| Dataset & Split | Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Abstention F1 | Latency p50/p95/p99 (ms) | p95 std (ms) |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        "| `benchmark_v2` val | `hybrid` | 0.9000 | 0.9500 | 0.9100 | 0.9200 | 0.7500 | 10.00 / 15.00 / 20.00 | 0.50 |\n"
        "| `benchmark_v2` test | `hybrid` | 0.9000 | 0.9500 | 0.9100 | 0.9200 | 0.7500 | 10.00 / 15.00 / 20.00 | 0.50 |\n"
    )
    readme.write_text(table, encoding="utf-8")
    eval_doc.write_text(table, encoding="utf-8")
    ok2, errs2 = check_readme_consistency(readme, res_dir, eval_doc_path=eval_doc)
    assert ok2 and not errs2
    # Mutating a single latency cell must fail structured table verification.
    drifted = table.replace("10.00 / 15.00 / 20.00", "10.00 / 99.99 / 20.00", 1)
    eval_doc.write_text(drifted, encoding="utf-8")
    ok3, errs3 = check_readme_consistency(readme, res_dir, eval_doc_path=eval_doc)
    assert not ok3 and any("latency_p50_p95_p99" in e for e in errs3)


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
