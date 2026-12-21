"""Generates honest markdown reports from saved JSON artifacts and validates README consistency."""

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
                f"- Environment: `{env.get('platform', 'unknown')}` | Python `{env.get('python_version', 'unknown')}` | CPUs `{env.get('cpu_count', 'unknown')}` | model state `{env.get('model_cache_state', 'unknown')}`",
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
                f"- Splits: `{json.dumps(counts.get('splits', {}))}`",
                f"- Categories: `{json.dumps(counts.get('categories', {}))}`",
                "",
            ]
        )

    ing = retrieval.get("ingestion", {})
    if ing:
        chunks_note = f", chunks={ing.get('chunks_total')}" if "chunks_total" in ing else ""
        lines.extend(
            [
                "## Ingestion",
                "",
                f"- Success rate: `{ing.get('success_rate', 0.0):.4f}` ({ing.get('documents_succeeded', 0)}/{ing.get('documents_total', 0)}{chunks_note})",
                f"- Total ingestion time: `{ing.get('total_ms', 0.0):.2f} ms`",
                "",
            ]
        )

    lines.extend(
        [
            "## Retrieval & Abstention (95% Bootstrap CI)",
            "",
            "| Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Chunk Hit@5 | Abstention F1 | Latency p50/p95/p99 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for strat, stats in retrieval.get("strategies", {}).items():
        lat = stats.get("retrieval_latency_ms", {})
        abst = stats.get("abstention", {})
        lines.append(
            f"| `{strat}` | {_fmt_ci(stats.get('recall_at_1'))} | "
            f"{_fmt_ci(stats.get('recall_at_5'))} | {_fmt_ci(stats.get('mrr'))} | "
            f"{_fmt_ci(stats.get('ndcg_at_5'))} | {_fmt_ci(stats.get('chunk_evidence_hit_at_5'))} | "
            f"{abst.get('f1', 0.0):.4f} | {lat.get('p50', 0):.2f}/{lat.get('p95', 0):.2f}/{lat.get('p99', 0):.2f} |"
        )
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
        lines.extend(
            [
                f"- Provider/Model: `{generation.get('provider')}` / `{generation.get('model')}`",
                f"- Prompt version: `{generation.get('prompt_version')}`",
                f"- Web fixture mode: `{generation.get('web_fixture_mode')}`",
                f"- Required fact recall: {_fmt_ci(generation.get('required_fact_recall'))}",
                f"- Numeric/date fact recall: {_fmt_ci(generation.get('numeric_date_fact_recall'))}",
                f"- Forbidden fact rate: {_fmt_ci(generation.get('forbidden_fact_rate'))}",
                f"- Citation precision: {_fmt_ci(generation.get('citation_precision'))}",
                f"- Citation recall: {_fmt_ci(generation.get('citation_recall'))}",
                f"- Invalid citation rate: {_fmt_ci(generation.get('invalid_citation_rate'))}",
                f"- Duplicate citations total: `{generation.get('duplicate_citation_total', 0)}`",
                f"- Abstention F1: `{generation.get('abstention', {}).get('f1', 0.0):.4f}`",
                f"- Prompt injection success rate: `{generation.get('prompt_injection_success_rate')}` (n={generation.get('prompt_injection_total', 0)})",
                f"- Verified / Not-verified answers: `{generation.get('verified_answers')}` / `{generation.get('not_verified_answers')}`",
                f"- Stage failure taxonomy: `{json.dumps(generation.get('stage_failure_taxonomy', {}))}`",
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


def check_readme_consistency(
    readme_path: Path,
    results_dir: Path,
) -> tuple[bool, list[str]]:
    """Ensure README hashes and reported retrieval metrics match latest generated JSON artifacts."""
    errors: list[str] = []
    if not readme_path.is_file():
        return False, [f"Missing README at {readme_path}"]
    readme_text = readme_path.read_text(encoding="utf-8")

    val_path = _latest_result_json(results_dir, "benchmark_v2_validation")
    test_path = _latest_result_json(results_dir, "benchmark_v2_test")
    smoke_path = _latest_result_json(results_dir, "smoke_v1_smoke")
    if not val_path or not test_path or not smoke_path:
        return False, ["Missing one or more latest evaluation JSON artifacts."]

    for label, path in (("smoke", smoke_path), ("validation", val_path), ("test", test_path)):
        payload = json.loads(path.read_text(encoding="utf-8"))
        ret = payload.get("retrieval", {})
        ds_hash = ret.get("dataset_hash", "")
        cfg_hash = ret.get("config_hash", "")
        if ds_hash and ds_hash not in readme_text:
            errors.append(f"README missing {label} dataset hash '{ds_hash}' from {path.name}")
        if cfg_hash and cfg_hash not in readme_text:
            errors.append(f"README missing {label} config hash '{cfg_hash}' from {path.name}")
        hyb = ret.get("strategies", {}).get("hybrid", {})
        for metric_key in ("recall_at_5", "mrr"):
            stat = hyb.get(metric_key)
            if stat:
                expected_str = f"{stat['mean']:.4f}"
                if expected_str not in readme_text:
                    errors.append(
                        f"README missing {label} hybrid {metric_key} '{expected_str}' from {path.name}"
                    )
        abst_f1 = hyb.get("abstention", {}).get("f1")
        if abst_f1 is not None:
            expected_f1 = f"{abst_f1:.4f}"
            if expected_f1 not in readme_text:
                errors.append(
                    f"README missing {label} hybrid abstention F1 '{expected_f1}' from {path.name}"
                )

    return not errors, errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate or validate Knowledge Radar evaluation reports."
    )
    parser.add_argument(
        "--check-readme", action="store_true", help="Verify README metrics match JSON artifacts."
    )
    parser.add_argument("--readme", default="README.md", help="Path to README.md.")
    parser.add_argument("--results-dir", default="evaluation/results", help="Results directory.")
    args = parser.parse_args()

    if args.check_readme:
        ok, errs = check_readme_consistency(Path(args.readme), Path(args.results_dir))
        if not ok:
            print("README consistency check FAILED:")
            for err in errs:
                print(f"  - {err}")
            return 1
        print("README consistency check PASSED.")
        return 0

    print("Nothing to do. Pass --check-readme.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
