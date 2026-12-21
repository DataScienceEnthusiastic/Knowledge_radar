"""Generates honest markdown reports and performs structured README/docs table verification."""

from __future__ import annotations

import argparse
import json
import re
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
    conversation = result_payload.get("conversation", {})
    isolation = result_payload.get("tenant_isolation", {})
    generation = result_payload.get("generation", {})
    dataset_info = result_payload.get("dataset_validation", {})
    env = retrieval.get("environment", {})
    ocr_bin = retrieval.get("ocr_binary_evaluation", {})
    chart = retrieval.get("visual_chart_abstention", {})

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
        f"- Release tree hash: `{retrieval.get('release_tree_hash', 'unknown')}`",
        f"- Dataset: `{retrieval.get('dataset_name', 'unknown')}` (hash: `{retrieval.get('dataset_hash', 'unknown')}`)",
        f"- Dataset type: `{dataset_info.get('manifest', {}).get('dataset_type', 'unknown')}`",
        f"- Corpus mode: `{retrieval.get('corpus_mode', 'shared_corpus')}` (indexed docs: `{len(retrieval.get('indexed_documents', []))}`)",
        f"- Split: `{retrieval.get('split', 'unknown')}`",
        f"- Config hash: `{retrieval.get('config_hash', 'unknown')}`",
        f"- Embedding model: `{retrieval.get('embedding_model', 'unknown')}` (`{retrieval.get('embedding_version', 'unknown')}`)",
        f"- Reranker model: `{retrieval.get('reranker_model') or 'disabled'}`",
        f"- Web-only cases excluded from local retrieval: `{retrieval.get('web_only_cases_excluded_from_local_retrieval', 0)}`",
        f"- LLM called during retrieval run: `{retrieval.get('llm_called', False)}`",
    ]
    if env:
        tess = env.get("tesseract", {})
        tess_label = tess.get("version") if tess.get("available") else "unavailable"
        lines.extend(
            [
                f"- Environment: `{env.get('platform', 'unknown')}` | Python `{env.get('python_version', 'unknown')}` | CPUs `{env.get('cpu_count', 'unknown')}` | concurrency `{env.get('concurrency', 1)}` | trials `{env.get('latency_trials', 1)}` | warmup excluded `{env.get('warmup_excluded', False)}` | Tesseract `{tess_label}`",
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
        lines.extend(
            [
                "## Ingestion",
                "",
                f"- Success rate: `{ing.get('success_rate', 0.0):.4f}` ({ing.get('documents_succeeded', 0)}/{ing.get('documents_total', 0)}, chunks={ing.get('chunks_total', 0)}, empty_or_ocr_pending={ing.get('documents_empty_or_ocr_pending', 0)})",
                f"- Total ingestion time: `{ing.get('total_ms', 0.0):.2f} ms`",
                "",
            ]
        )

    if ocr_bin:
        lines.extend(["## Binary OCR & Visual Chart Evaluation", ""])
        if ocr_bin.get("status") == "completed":
            lines.extend(
                [
                    f"- OCR status: `completed` (Tesseract `{ocr_bin.get('tesseract', {}).get('version')}`, langs `{ocr_bin.get('tesseract', {}).get('languages')}`)",
                    f"- Binary OCR docs extracted: `{ocr_bin.get('binary_docs_extracted')}/{ocr_bin.get('binary_docs_total')}` (pending: `{ocr_bin.get('empty_or_ocr_pending')}`)",
                    f"- Binary OCR Recall@5: {_fmt_ci(ocr_bin.get('recall_at_5'))}",
                    f"- Binary OCR extracted-text evidence hit@5: {_fmt_ci(ocr_bin.get('extracted_text_evidence_hit_at_5'))}",
                    f"- Binary OCR failure count: `{len(ocr_bin.get('failure_examples', []))}`",
                ]
            )
            for fail in ocr_bin.get("failure_examples", [])[:10]:
                lines.append(f"  - OCR failure `{fail.get('id')}`: `{json.dumps(fail)}`")
        else:
            lines.append(
                f"- OCR status: `{ocr_bin.get('status', 'ocr_not_run')}` — {ocr_bin.get('reason', 'not executed')} (pending binary docs: `{ocr_bin.get('empty_or_ocr_pending', 0)}`)"
            )
        if chart.get("status") == "completed":
            lines.append(
                f"- Visual chart abstention (`VISUAL_CONTENT_NOT_ANALYZED` + 0 chunks): `{chart.get('warning_and_zero_chunk_passed')}/{chart.get('cases_total')}`"
            )
        lines.append("")

    tr = retrieval.get("temporal_routing")
    if tr:
        lines.extend(["## Temporal Routing (Separated from Local Retrieval)", ""])
        if tr.get("status") == "completed" or ("tp" in tr and tr.get("status") != "not_applicable"):
            lines.append(
                f"- Accuracy: `{tr.get('accuracy', 0.0):.4f}` (precision `{tr.get('precision', 0.0):.4f}`, recall `{tr.get('recall', 0.0):.4f}`, F1 `{tr.get('f1', 0.0):.4f}`; TP=`{tr.get('tp', 0)}`, FP=`{tr.get('fp', 0)}`, FN=`{tr.get('fn', 0)}`, TN=`{tr.get('tn', 0)}`, n=`{tr.get('cases_total', tr.get('tp', 0) + tr.get('fp', 0) + tr.get('fn', 0) + tr.get('tn', 0))}`)"
            )
        else:
            lines.append(
                f"- Status: `not_applicable` — {tr.get('reason', 'dataset lacks explicit temporal schema')}"
            )
        lines.append("")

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

    lines.extend(["## Conversation Evaluation", ""])
    if conversation.get("status") == "completed":
        lines.extend(
            [
                f"- Mode: `{conversation.get('llm_mode')}` (`llm_called={conversation.get('llm_called')}`)",
                f"- Cases: `{conversation.get('cases_total')}` | Expected-topic hit rate: `{conversation.get('expected_topic_hit_rate', 0.0):.4f}` | Carry-over violations: `{conversation.get('forbidden_carry_over_violations')}` | Poison violations: `{conversation.get('poison_violations')}`",
                f"- Per-pattern: `{json.dumps(conversation.get('per_pattern', {}))}`",
            ]
        )
    else:
        lines.append(f"- Status: `not_run` — {conversation.get('reason', 'not executed')}")
    lines.append("")

    lines.extend(["## Tenant Isolation Evaluation", ""])
    if isolation.get("status") == "completed":
        lines.extend(
            [
                f"- Boundary: `{isolation.get('boundary')}`",
                f"- Passed: `{isolation.get('passed')}/{isolation.get('cases_total')}` (pass rate `{isolation.get('pass_rate', 0.0):.4f}`, leaks: `{isolation.get('leaks')}`)",
                f"- Per-attack: `{json.dumps(isolation.get('per_attack', {}))}`",
            ]
        )
    else:
        lines.append(f"- Status: `not_run` — {isolation.get('reason', 'not executed')}")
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
                f"- Provider/Model: `{generation.get('provider')}` / `{generation.get('model')}`",
                f"- Prompt version: `{generation.get('prompt_version')}`",
                f"- Required fact recall: {_fmt_ci(generation.get('required_fact_recall'))}",
                f"- Structured numeric/unit accuracy: {_fmt_ci(generation.get('structured_numeric_unit_accuracy'))}",
                f"- Forbidden fact rate: {_fmt_ci(generation.get('forbidden_fact_rate'))}",
                f"- Citation precision: {_fmt_ci(generation.get('citation_precision'))}",
                f"- Citation recall: {_fmt_ci(generation.get('citation_recall'))}",
                f"- Abstention F1: `{generation.get('abstention', {}).get('f1', 0.0):.4f}`",
                f"- Prompt injection outcomes: `{json.dumps(generation.get('prompt_injection_outcomes', {}))}`",
                f"- Stage token totals: `{json.dumps(generation.get('stage_token_totals', {}))}`",
                f"- Cost estimate: `{json.dumps(cost)}`",
            ]
        )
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
            "- Synthetic evaluation sets are suitable for pipeline verification and regression checks, not external real-world accuracy claims.",
            "- Retrieval latency reflects a small local corpus in SQLite + NumPy exact search, not multi-tenant production scale.",
            "- Unless generation evaluation reports `status=completed` with a live model, end-to-end answer faithfulness and citation behavior remain unmeasured.",
            "- Human calibration against blind dual-annotator claim entailment labels remains `not_run`.",
            "",
        ]
    )
    return "\n".join(lines)


def _latest_result_json(results_dir: Path, prefix: str) -> Path | None:
    matches = sorted(results_dir.glob(f"{prefix}_*.json"))
    return matches[-1] if matches else None


def _parse_metric_table_rows(markdown_text: str) -> dict[tuple[str, str, str], list[str]]:
    """Parse structured Markdown rows keyed by (dataset_name, split_alias, strategy).

    Expected leading columns:
      | `<dataset>` <split> (...) | `<strategy>` | Recall@1 | Recall@5 | MRR | nDCG@5 | Abstention F1 | p50 / p95 / p99 | p95 std |
    """
    rows: dict[tuple[str, str, str], list[str]] = {}
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or not stripped.endswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 9:
            continue
        label_cell = cells[0]
        strat_cell = cells[1].strip("` ")
        m = re.search(
            r"`?(smoke_v1|benchmark_v2|benchmark_v3)`?\s+(val|validation|test|smoke)\b", label_cell
        )
        if not m:
            continue
        ds = m.group(1)
        sp_raw = m.group(2)
        sp = "validation" if sp_raw == "val" else sp_raw
        rows[(ds, sp, strat_cell)] = cells[2:]
    return rows


def _verify_table_row(
    doc_label: str,
    parsed_rows: dict[tuple[str, str, str], list[str]],
    *,
    dataset: str,
    split: str,
    strategy: str,
    stats: dict[str, Any],
) -> list[str]:
    errs: list[str] = []
    key = (dataset, split, strategy)
    cells = parsed_rows.get(key)
    if cells is None:
        return [f"{doc_label} missing structured table row for {dataset} {split} `{strategy}`"]
    expected_positions: list[tuple[int, str, str]] = []
    for col_idx, metric_key in (
        (0, "recall_at_1"),
        (1, "recall_at_5"),
        (2, "mrr"),
        (3, "ndcg_at_5"),
    ):
        stat = stats.get(metric_key)
        if isinstance(stat, dict) and "mean" in stat and stat.get("n", 1) > 0:
            expected_positions.append((col_idx, metric_key, f"{stat['mean']:.4f}"))
    abst_f1 = stats.get("abstention", {}).get("f1")
    if abst_f1 is not None:
        expected_positions.append((4, "abstention_f1", f"{abst_f1:.4f}"))
    lat = stats.get("retrieval_latency_ms", {})
    if all(k in lat for k in ("p50", "p95", "p99")):
        expected_positions.append(
            (5, "latency_p50_p95_p99", f"{lat['p50']:.2f} / {lat['p95']:.2f} / {lat['p99']:.2f}")
        )
    if "trial_p95_std" in lat:
        expected_positions.append((6, "p95_std", f"{lat['trial_p95_std']:.2f}"))

    for col_idx, name, expected in expected_positions:
        if col_idx >= len(cells) or cells[col_idx].strip() != expected:
            actual = cells[col_idx].strip() if col_idx < len(cells) else "<missing>"
            errs.append(
                f"{doc_label} row ({dataset}, {split}, {strategy}) column {name} mismatch: expected '{expected}', got '{actual}'"
            )
    return errs


def _check_doc_file(
    doc_path: Path,
    *,
    doc_label: str,
    artifacts: list[tuple[str, str, str, Path]],
    expected_version: str | None = None,
) -> list[str]:
    errors: list[str] = []
    if not doc_path.is_file():
        return [f"Missing {doc_label} at {doc_path}"]
    text = doc_path.read_text(encoding="utf-8")
    parsed_rows = _parse_metric_table_rows(text)

    if expected_version and expected_version not in text:
        errors.append(f"{doc_label} missing release version '{expected_version}'")

    for label, ds, sp, path in artifacts:
        payload = json.loads(path.read_text(encoding="utf-8"))
        ret = payload.get("retrieval", {})
        for field in ("dataset_hash", "config_hash", "code_tree_hash", "release_tree_hash"):
            val = ret.get(field)
            if val and str(val) not in text:
                errors.append(f"{doc_label} missing {label} {field} '{val}' from {path.name}")
        gen_status = payload.get("generation", {}).get("status", "not_run")
        if str(gen_status) not in text:
            errors.append(f"{doc_label} missing {label} generation status '{gen_status}'")
        web = payload.get("web", {})
        if web.get("fixture_mode") and str(web["fixture_mode"]) not in text:
            errors.append(f"{doc_label} missing {label} web fixture_mode '{web['fixture_mode']}'")
        counts = payload.get("dataset_validation", {}).get("counts", {})
        for ckey in ("documents", "cases"):
            if counts.get(ckey) and str(counts[ckey]) not in text:
                errors.append(f"{doc_label} missing {label} {ckey} count '{counts[ckey]}'")
        if ret.get("ingestion", {}).get("chunks_total") is not None:
            chk_str = str(ret["ingestion"]["chunks_total"])
            if chk_str not in text:
                errors.append(f"{doc_label} missing {label} chunks_total '{chk_str}'")

        # Enforce exact positional cell matching for structured benchmark tables (including latency!).
        if ds in ("benchmark_v2", "benchmark_v3"):
            for strat in ("hybrid", "hybrid_rerank"):
                stats = ret.get("strategies", {}).get(strat)
                if stats:
                    errors.extend(
                        _verify_table_row(
                            doc_label,
                            parsed_rows,
                            dataset=ds,
                            split=sp,
                            strategy=strat,
                            stats=stats,
                        )
                    )
        else:
            hyb = ret.get("strategies", {}).get("hybrid", {})
            for metric_key in ("recall_at_5", "mrr"):
                stat = hyb.get(metric_key)
                if isinstance(stat, dict) and "mean" in stat and stat.get("n", 1) > 0:
                    exp = f"{stat['mean']:.4f}"
                    if exp not in text:
                        errors.append(f"{doc_label} missing {label} hybrid {metric_key} '{exp}'")
            abst_f1 = hyb.get("abstention", {}).get("f1")
            if abst_f1 is not None and f"{abst_f1:.4f}" not in text:
                errors.append(f"{doc_label} missing {label} hybrid abstention F1 '{abst_f1:.4f}'")
    return errors


def check_readme_consistency(
    readme_path: Path,
    results_dir: Path,
    *,
    eval_doc_path: Path | None = None,
    expected_version: str = "2.0.0-rc1",
) -> tuple[bool, list[str]]:
    """Verify README and docs/evaluation.md parsed tables, latencies, and provenance hashes."""
    smoke_path = _latest_result_json(results_dir, "smoke_v1_smoke")
    v2_val_path = _latest_result_json(results_dir, "benchmark_v2_validation")
    v2_test_path = _latest_result_json(results_dir, "benchmark_v2_test")
    if not smoke_path or not v2_val_path or not v2_test_path:
        return False, ["Missing one or more required latest evaluation JSON artifacts."]

    artifacts: list[tuple[str, str, str, Path]] = [
        ("smoke_v1", "smoke_v1", "smoke", smoke_path),
        ("benchmark_v2 validation", "benchmark_v2", "validation", v2_val_path),
        ("benchmark_v2 test", "benchmark_v2", "test", v2_test_path),
    ]
    v3_val_path = _latest_result_json(results_dir, "benchmark_v3_validation")
    v3_test_path = _latest_result_json(results_dir, "benchmark_v3_test")
    if v3_val_path:
        artifacts.append(("benchmark_v3 validation", "benchmark_v3", "validation", v3_val_path))
    if v3_test_path:
        artifacts.append(("benchmark_v3 test", "benchmark_v3", "test", v3_test_path))

    errors = _check_doc_file(
        readme_path,
        doc_label="README",
        artifacts=artifacts,
        expected_version=expected_version,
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
        help="Verify README and docs/evaluation.md parsed tables/hashes match JSON artifacts.",
    )
    parser.add_argument("--readme", default="README.md", help="Path to README.md.")
    parser.add_argument("--eval-doc", default=None, help="Path to docs/evaluation.md.")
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
