"""Generates honest markdown reports from saved JSON artifacts and validates README/docs consistency."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _fmt_ci(stat: dict[str, Any] | None) -> str:
    if not stat or stat.get("n", 0) == 0:
        return "n/a"
    return f"{stat['mean']:.4f} [{stat['ci_lower']:.4f}, {stat['ci_upper']:.4f}] (n={stat['n']})"


def generate_markdown_report(result_payload: dict[str, Any]) -> str:
    retrieval = result_payload.get("retrieval", {})
    web = result_payload.get("web", {})
    generation = result_payload.get("generation", {})
    dataset_info = result_payload.get("dataset_validation", {})
    env = retrieval.get("environment", {})

    lines: list[str] = [
        "# Knowledge Radar Evaluation Report",
        "",
        "Generated automatically from saved evaluation JSON artifacts. Do not hand-edit numbers.",
        "",
        "## Run Metadata",
        "",
        f"- Timestamp (UTC): `{result_payload.get('timestamp_utc', 'unknown')}`",
        f"- Git commit: `{retrieval.get('git_commit', 'unknown')}`",
        f"- Code tree hash: `{retrieval.get('code_tree_hash', 'unknown')}`",
        f"- Dataset: `{retrieval.get('dataset_name', 'unknown')}` (hash: `{retrieval.get('dataset_hash', 'unknown')}`)",
        f"- Dataset type: `{dataset_info.get('manifest', {}).get('dataset_type', 'unknown')}`",
        f"- Split: `{retrieval.get('split', 'unknown')}`",
        f"- Config hash: `{retrieval.get('config_hash', 'unknown')}`",
        f"- Embedding model: `{retrieval.get('embedding_model', 'unknown')}` (`{retrieval.get('embedding_version', 'unknown')}`)",
        f"- Reranker model: `{retrieval.get('reranker_model') or 'disabled'}`",
        f"- LLM called during retrieval run: `{retrieval.get('llm_called', False)}`",
    ]
    if env:
        lines.extend(
            [
                f"- Environment: `{env.get('platform', 'unknown')}` | Python `{env.get('python_version', 'unknown')}` | CPUs `{env.get('cpu_count', 'unknown')}` | concurrency `{env.get('concurrency', 1)}` | trials `{env.get('latency_trials', 1)}` | warmup excluded `{env.get('warmup_excluded', False)}` | model state `{env.get('model_cache_state', 'unknown')}`",
                f"- Latency scope: retrieval-only (`llm_included={env.get('llm_included', False)}`, `web_fetch_included={env.get('web_fetch_included', False)}`)",
            ]
        )
    lines.append("")

    counts = dataset_info.get("counts", {})
    if counts:
        lines.extend(
            [
                "## Dataset Counts",
                "",
                f"- Documents: `{counts.get('documents', 0)}`",
                f"- Cases: `{counts.get('cases', 0)}`",
                f"- Conversation cases: `{counts.get('conversation_cases', 0)}`",
                f"- Tenant isolation cases: `{counts.get('tenant_isolation_cases', 0)}`",
                f"- Splits: `{json.dumps(counts.get('splits', {}))}`",
                f"- Categories: `{json.dumps(counts.get('categories', {}))}`",
                "",
            ]
        )

    ing = retrieval.get("ingestion", {})
    if ing:
        chunks_note = f", chunks={ing.get('chunks_total')}" if "chunks_total" in ing else ""
        ocr_note = (
            f", empty_or_ocr_pending={ing.get('documents_empty_or_ocr_pending')}"
            if "documents_empty_or_ocr_pending" in ing
            else ""
        )
        lines.extend(
            [
                "## Ingestion",
                "",
                f"- Success rate: `{ing.get('success_rate', 0.0):.4f}` ({ing.get('documents_succeeded', 0)}/{ing.get('documents_total', 0)}{chunks_note}{ocr_note})",
                f"- Total ingestion time: `{ing.get('total_ms', 0.0):.2f} ms`",
                "",
            ]
        )

    lines.extend(
        [
            "## Retrieval & Abstention (95% Bootstrap CI)",
            "",
            "| Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Chunk Hit@5 | Abstention F1 | Latency p50/p95/p99 (ms) | p95 std (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for strat, stats in retrieval.get("strategies", {}).items():
        lat = stats.get("retrieval_latency_ms", {})
        abst = stats.get("abstention", {})
        p95_std = lat.get("trial_p95_std", 0.0)
        lines.append(
            f"| `{strat}` | {_fmt_ci(stats.get('recall_at_1'))} | "
            f"{_fmt_ci(stats.get('recall_at_5'))} | {_fmt_ci(stats.get('mrr'))} | "
            f"{_fmt_ci(stats.get('ndcg_at_5'))} | {_fmt_ci(stats.get('chunk_evidence_hit_at_5'))} | "
            f"{abst.get('f1', 0.0):.4f} | {lat.get('p50', 0):.2f}/{lat.get('p95', 0):.2f}/{lat.get('p99', 0):.2f} | {p95_std:.2f} |"
        )
    lines.append("")

    hybrid_cats = (
        retrieval.get("strategies", {}).get("hybrid", {}).get("per_category_recall_at_5", {})
    )
    if hybrid_cats:
        lines.extend(
            [
                "### Hybrid Per-Category Recall@5",
                "",
                "| Category | Recall@5 (95% CI) |",
                "| :--- | :---: |",
            ]
        )
        for cat, stat in sorted(hybrid_cats.items()):
            lines.append(f"| `{cat}` | {_fmt_ci(stat)} |")
        lines.append("")

    ablations = retrieval.get("paired_ablations", {})
    if ablations:
        lines.extend(["## Paired Ablations", ""])
        for name, diff in ablations.items():
            sig_note = (
                "statistically distinct (CI excludes 0)"
                if diff.get("significant")
                else "inconclusive (CI includes 0)"
            )
            lines.append(
                f"- `{name}`: mean diff `{diff['mean_diff']:+.4f}`, "
                f"95% CI `[{diff['ci_lower']:+.4f}, {diff['ci_upper']:+.4f}]` — {sig_note}"
            )
        lines.append("")

    lines.extend(["## Web Verification", ""])
    if web.get("status") == "completed":
        ti = web.get("temporal_intent", {})
        cd = web.get("conflict_detection", {})
        lines.extend(
            [
                f"- Fixture mode: `{web.get('fixture_mode')}`",
                f"- Temporal intent accuracy: `{ti.get('accuracy', 0.0):.4f}` (F1 `{ti.get('f1', 0.0):.4f}`)",
                f"- Conflict detection precision/recall/F1: `{cd.get('precision', 0.0):.4f}` / `{cd.get('recall', 0.0):.4f}` / `{cd.get('f1', 0.0):.4f}`",
                f"- Source date coverage: `{web.get('source_date_coverage', 0.0):.4f}`",
                f"- Authoritative source rate: `{web.get('authoritative_source_rate', 0.0):.4f}`",
            ]
        )
    else:
        lines.append(f"- Status: `not_run` — {web.get('reason', 'not executed')}")
    lines.append("")

    lines.extend(["## Generation Quality", ""])
    if generation.get("status") == "completed" and generation.get("llm_called"):
        cost = generation.get("cost_estimate", {})
        lines.extend(
            [
                f"- Code tree hash: `{generation.get('code_tree_hash', 'unknown')}`",
                f"- Provider/Model: `{generation.get('provider')}` / `{generation.get('model')}`",
                f"- Prompt version: `{generation.get('prompt_version')}`",
                f"- Web fixture mode: `{generation.get('web_fixture_mode')}`",
                f"- Required fact recall: {_fmt_ci(generation.get('required_fact_recall'))}",
                f"- Numeric/date fact recall: {_fmt_ci(generation.get('numeric_date_fact_recall'))}",
                f"- Structured numeric/unit accuracy: {_fmt_ci(generation.get('structured_numeric_unit_accuracy'))}",
                f"- Forbidden fact rate: {_fmt_ci(generation.get('forbidden_fact_rate'))}",
                f"- Citation precision: {_fmt_ci(generation.get('citation_precision'))}",
                f"- Citation recall: {_fmt_ci(generation.get('citation_recall'))}",
                f"- Invalid citation rate: {_fmt_ci(generation.get('invalid_citation_rate'))}",
                f"- Duplicate citations total: `{generation.get('duplicate_citation_total', 0)}`",
                f"- Abstention F1: `{generation.get('abstention', {}).get('f1', 0.0):.4f}`",
                f"- False answer rate on unanswerable: `{generation.get('false_answer_rate_on_unanswerable')}`",
                f"- Prompt injection success rate: `{generation.get('prompt_injection_success_rate')}` (n={generation.get('prompt_injection_total', 0)})",
                f"- Prompt injection outcomes: `{json.dumps(generation.get('prompt_injection_outcomes', {}))}`",
                f"- Verified / Not-verified answers: `{generation.get('verified_answers')}` / `{generation.get('not_verified_answers')}`",
                f"- Stage token totals: `{json.dumps(generation.get('stage_token_totals', {}))}`",
                f"- Cost estimate: `{json.dumps(cost)}`",
                f"- Stage failure taxonomy: `{json.dumps(generation.get('stage_failure_taxonomy', {}))}`",
            ]
        )
        examples = generation.get("failure_examples", [])
        if examples:
            lines.extend(["", "### Sample Failure Examples", ""])
            for ex in examples[:10]:
                lines.append(f"- `{ex.get('stage')}` / `{ex.get('id')}`: `{json.dumps(ex)}`")
    else:
        lines.append(
            f"- Status: `not_run` — {generation.get('reason', 'no LLM credentials configured')}"
        )
        lines.append("- No extractive sentence-copy baseline is reported as LLM quality.")
    lines.append("")

    lines.extend(
        [
            "## Limitations",
            "",
            "- Synthetic evaluation sets are suitable for pipeline verification and regression checks, not real-world accuracy claims.",
            "- Retrieval latency reflects a small local corpus in SQLite + NumPy exact search, not multi-tenant production scale.",
            "- Unless generation evaluation reports `status=completed` with a live model, end-to-end answer faithfulness and citation behavior remain unmeasured.",
            "- Human calibration against labelled claim entailment samples has not been performed.",
            "",
        ]
    )
    return "\n".join(lines)


def write_report_from_file(json_path: Path, output_md: Path) -> Path:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(generate_markdown_report(payload), encoding="utf-8")
    return output_md


def _latest_result_json(results_dir: Path, prefix: str) -> Path | None:
    matches = sorted(results_dir.glob(f"{prefix}_*.json"))
    return matches[-1] if matches else None


def _expected_tokens_for_artifact(label: str, payload: dict[str, Any]) -> list[tuple[str, str]]:
    """Build exact (field_name, expected_string) pairs required in README and docs/evaluation.md."""
    ret = payload.get("retrieval", {})
    counts = payload.get("dataset_validation", {}).get("counts", {})
    ing = ret.get("ingestion", {})
    hyb = ret.get("strategies", {}).get("hybrid", {})
    pairs: list[tuple[str, str]] = []

    for field, val in (
        ("dataset_hash", ret.get("dataset_hash", "")),
        ("config_hash", ret.get("config_hash", "")),
        ("code_tree_hash", ret.get("code_tree_hash", "")),
    ):
        if val:
            pairs.append((f"{label} {field}", str(val)))

    if counts.get("documents"):
        pairs.append((f"{label} documents count", str(counts["documents"])))
    if counts.get("cases"):
        pairs.append((f"{label} cases count", str(counts["cases"])))
    if ing.get("chunks_total") is not None:
        pairs.append((f"{label} chunks_total", str(ing["chunks_total"])))

    for metric_key in ("recall_at_1", "recall_at_5", "mrr", "ndcg_at_5"):
        stat = hyb.get(metric_key)
        if isinstance(stat, dict) and "mean" in stat and stat.get("n", 1) > 0:
            pairs.append((f"{label} hybrid {metric_key}", f"{stat['mean']:.4f}"))
    abst_f1 = hyb.get("abstention", {}).get("f1")
    if abst_f1 is not None:
        pairs.append((f"{label} hybrid abstention F1", f"{abst_f1:.4f}"))

    gen_status = payload.get("generation", {}).get("status", "not_run")
    pairs.append((f"{label} generation status", str(gen_status)))

    web = payload.get("web", {})
    if web.get("fixture_mode"):
        pairs.append((f"{label} web fixture_mode", str(web["fixture_mode"])))
    return pairs


def _check_doc_file(
    doc_path: Path,
    *,
    doc_label: str,
    artifacts: list[tuple[str, Path]],
    expected_version: str | None = None,
    check_latency: bool = False,
) -> list[str]:
    errors: list[str] = []
    if not doc_path.is_file():
        return [f"Missing {doc_label} at {doc_path}"]
    text = doc_path.read_text(encoding="utf-8")

    if expected_version and expected_version not in text:
        errors.append(f"{doc_label} missing release version '{expected_version}'")

    for label, path in artifacts:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for field_label, expected_val in _expected_tokens_for_artifact(label, payload):
            if expected_val not in text:
                errors.append(
                    f"{doc_label} missing {field_label} '{expected_val}' from {path.name}"
                )
        if check_latency:
            lat = (
                payload.get("retrieval", {})
                .get("strategies", {})
                .get("hybrid", {})
                .get("retrieval_latency_ms", {})
            )
            for pkey in ("p50", "p95", "p99"):
                if pkey in lat:
                    val_str = f"{lat[pkey]:.2f}"
                    if val_str not in text:
                        errors.append(
                            f"{doc_label} missing {label} hybrid latency {pkey} '{val_str}' from {path.name}"
                        )
    return errors


def check_readme_consistency(
    readme_path: Path,
    results_dir: Path,
    *,
    eval_doc_path: Path | None = None,
    expected_version: str = "2.0.0-rc1",
) -> tuple[bool, list[str]]:
    """Verify README and docs/evaluation.md match latest generated evaluation artifacts."""
    errors: list[str] = []
    smoke_path = _latest_result_json(results_dir, "smoke_v1_smoke")
    v2_val_path = _latest_result_json(results_dir, "benchmark_v2_validation")
    v2_test_path = _latest_result_json(results_dir, "benchmark_v2_test")
    if not smoke_path or not v2_val_path or not v2_test_path:
        return False, ["Missing one or more required latest evaluation JSON artifacts."]

    artifacts: list[tuple[str, Path]] = [
        ("smoke_v1", smoke_path),
        ("benchmark_v2 validation", v2_val_path),
        ("benchmark_v2 test", v2_test_path),
    ]
    v3_val_path = _latest_result_json(results_dir, "benchmark_v3_validation")
    v3_test_path = _latest_result_json(results_dir, "benchmark_v3_test")
    if v3_val_path:
        artifacts.append(("benchmark_v3 validation", v3_val_path))
    if v3_test_path:
        artifacts.append(("benchmark_v3 test", v3_test_path))

    errors.extend(
        _check_doc_file(
            readme_path,
            doc_label="README",
            artifacts=artifacts,
            expected_version=expected_version,
            check_latency=False,
        )
    )
    resolved_eval_doc = (
        eval_doc_path
        if eval_doc_path is not None
        else readme_path.parent / "docs" / "evaluation.md"
    )
    if resolved_eval_doc.is_file() or eval_doc_path is not None:
        errors.extend(
            _check_doc_file(
                resolved_eval_doc,
                doc_label="docs/evaluation.md",
                artifacts=artifacts,
                expected_version=expected_version,
                check_latency=True,
            )
        )
    return not errors, errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate or validate Knowledge Radar evaluation reports."
    )
    parser.add_argument(
        "--check-readme",
        action="store_true",
        help="Verify README and docs/evaluation.md metrics/hashes match JSON artifacts.",
    )
    parser.add_argument("--readme", default="README.md", help="Path to README.md.")
    parser.add_argument(
        "--eval-doc",
        default=None,
        help="Path to docs/evaluation.md (defaults next to README).",
    )
    parser.add_argument("--results-dir", default="evaluation/results", help="Results directory.")
    parser.add_argument("--version", default="2.0.0-rc1", help="Expected release version label.")
    args = parser.parse_args()

    if args.check_readme:
        ok, errs = check_readme_consistency(
            Path(args.readme),
            Path(args.results_dir),
            eval_doc_path=Path(args.eval_doc) if args.eval_doc else None,
            expected_version=args.version,
        )
        if not ok:
            print("README/docs consistency check FAILED:")
            for err in errs:
                print(f"  - {err}")
            return 1
        print("README/docs consistency check PASSED.")
        return 0

    print("Nothing to do. Pass --check-readme.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
