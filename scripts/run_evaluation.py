"""CLI entry point for reproducible Knowledge Radar evaluation runs."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.datasets.validate import validate_dataset  # noqa: E402
from evaluation.report import generate_markdown_report  # noqa: E402
from evaluation.runners.conversation_runner import run_conversation_evaluation  # noqa: E402
from evaluation.runners.generation_runner import run_generation_evaluation  # noqa: E402
from evaluation.runners.isolation_runner import run_isolation_evaluation  # noqa: E402
from evaluation.runners.retrieval_runner import run_retrieval_evaluation  # noqa: E402
from evaluation.runners.web_runner import run_web_evaluation  # noqa: E402

from knowledge_radar.config import Settings  # noqa: E402
from knowledge_radar.domain.enums import ProviderId  # noqa: E402
from knowledge_radar.domain.models import EvaluationRunRecord  # noqa: E402
from knowledge_radar.retrieval.embeddings import FastEmbedProvider  # noqa: E402
from knowledge_radar.retrieval.reranker import FastEmbedCrossEncoderReranker  # noqa: E402
from knowledge_radar.storage.database import Database  # noqa: E402
from knowledge_radar.storage.repositories import EvaluationRunRepository  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Knowledge Radar evaluation.")
    parser.add_argument(
        "--dataset-dir",
        default="evaluation/datasets/benchmark_v2",
        help="Path to versioned dataset directory.",
    )
    parser.add_argument(
        "--split",
        default="validation",
        choices=["smoke", "validation", "test"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["bm25", "dense", "hybrid"],
        help="Retrieval strategies to ablate.",
    )
    parser.add_argument(
        "--with-reranker",
        action="store_true",
        help="Also evaluate real FastEmbed cross-encoder reranking.",
    )
    parser.add_argument(
        "--run-generation",
        action="store_true",
        help="Run generation evaluation using configured live LLM credentials.",
    )
    parser.add_argument(
        "--provider",
        default=None,
        choices=[p.value for p in ProviderId],
        help="Optional LLM provider override for --run-generation.",
    )
    parser.add_argument(
        "--latency-trials",
        type=int,
        default=3,
        help="Number of repeated retrieval latency trials (after warmup).",
    )
    parser.add_argument(
        "--results-dir",
        default="evaluation/results",
        help="Output directory for JSON and Markdown reports.",
    )
    parser.add_argument(
        "--record-db",
        default=None,
        help="Optional SQLite DB path to persist EvaluationRunRecord metadata.",
    )
    args = parser.parse_args()

    dataset_dir = ROOT / args.dataset_dir
    validation = validate_dataset(dataset_dir)
    if not validation["valid"]:
        print("Dataset validation FAILED:")
        for err in validation["errors"]:
            print(f"  - {err}")
        return 1

    settings = Settings()
    embedder = FastEmbedProvider(
        model_name=settings.embedding_model,
        model_version=settings.embedding_version,
        cache_dir=settings.embedding_cache_dir,
        expected_checksums=settings.parsed_embedding_checksums(),
    )
    reranker = (
        FastEmbedCrossEncoderReranker(
            model_name=settings.reranker_model,
            cache_dir=settings.embedding_cache_dir,
        )
        if args.with_reranker
        else None
    )
    strategies = list(args.strategies)
    if args.with_reranker and "hybrid_rerank" not in strategies:
        strategies.append("hybrid_rerank")

    retrieval = run_retrieval_evaluation(
        dataset_dir=dataset_dir,
        split=args.split,
        settings=settings,
        embedding_provider=embedder,
        strategies=strategies,
        reranker=reranker,
        latency_trials=args.latency_trials,
    )
    web = run_web_evaluation(dataset_dir)
    conversation = run_conversation_evaluation(
        dataset_dir=dataset_dir,
        split=args.split,
        settings=settings,
        embedding_provider=embedder,
    )
    tenant_isolation = run_isolation_evaluation(
        dataset_dir=dataset_dir,
        split=args.split,
        settings=settings,
        embedding_provider=embedder,
    )
    if args.run_generation:
        generation = run_generation_evaluation(
            dataset_dir=dataset_dir,
            split=args.split,
            settings=settings,
            embedding_provider=embedder,
            provider=ProviderId(args.provider) if args.provider else None,
        )
    else:
        generation = {
            "status": "not_run",
            "reason": "Skipped (pass --run-generation with valid LLM API credentials or Ollama).",
            "llm_called": False,
        }

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset_validation": validation,
        "retrieval": retrieval,
        "web": web,
        "conversation": conversation,
        "tenant_isolation": tenant_isolation,
        "generation": generation,
    }
    results_dir = ROOT / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{dataset_dir.name}_{args.split}_{stamp}.json"
    md_path = results_dir / f"{dataset_dir.name}_{args.split}_{stamp}.md"
    latest_md = results_dir / f"latest_{args.split}_report.md"

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_text = generate_markdown_report(payload)
    md_path.write_text(md_text, encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    if args.record_db:
        db = Database(args.record_db)
        try:
            repo = EvaluationRunRepository(db)
            hyb_stats = retrieval.get("strategies", {}).get("hybrid", {})
            repo.save(
                EvaluationRunRecord(
                    run_id=f"eval_{uuid.uuid4().hex[:12]}",
                    git_commit=retrieval.get("git_commit", "unknown"),
                    dataset_name=dataset_dir.name,
                    dataset_version=str(validation.get("manifest", {}).get("version", "unknown")),
                    dataset_hash=retrieval.get("dataset_hash", "unknown"),
                    split=args.split,
                    config_hash=retrieval.get("config_hash", "unknown"),
                    provider=generation.get("provider"),
                    model=generation.get("model"),
                    prompt_version=settings.prompt_version,
                    finished_at=datetime.now(UTC),
                    result_paths=[str(json_path.relative_to(ROOT)), str(md_path.relative_to(ROOT))],
                    summary_metrics={
                        "hybrid_recall_at_5": hyb_stats.get("recall_at_5", {}).get("mean"),
                        "hybrid_mrr": hyb_stats.get("mrr", {}).get("mean"),
                        "hybrid_abstention_f1": hyb_stats.get("abstention", {}).get("f1"),
                        "generation_status": generation.get("status"),
                    },
                )
            )
        finally:
            db.close()

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
