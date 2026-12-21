# Evaluation Methodology & Results

Release status: **`2.0.0-rc1`** (live generation evaluation and human claim-entailment calibration are `not_run`).

## Pipeline Parity

Evaluation runners (`evaluation/runners/`) import and call the production `build_container`, `IngestionService`, `HybridRetriever`, `WebVerifier`, `classify_temporal_intent`, `compare_claim_texts`, and `QueryService`. No evaluation-only retriever, oracle snapshot ID, or extractive sentence-copy baseline is used for quality claims.

## Datasets

| Dataset | Type | Docs | Cases | Splits | Intended Use |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `evaluation/datasets/smoke_v1` | `synthetic_smoke` | 4 | 6 | `smoke: 6` | CI and pipeline sanity only |
| `evaluation/datasets/benchmark_v2` (v2.1.0) | `synthetic_engineering_benchmark` | 76 | 156 | `validation: 79`, `test: 77` | Leakage-free ablation & regression (NOT real-world corpus) |
| `evaluation/datasets/benchmark_v3` (v3.0.0) | `synthetic_real_format_benchmark` | 50 | 162 (+18 conv, +8 iso) | `validation: 81`, `test: 81` | Real-format PyMuPDF PDFs, PNG OCR/charts, same-filename pairs, long docs, web spoof fixtures, multi-surface injection (NOT external human-annotated data) |

Dataset hashes use LF-normalized text hashing (`evaluation/datasets/validate.py:compute_dataset_hash`). Code provenance is recorded via `code_tree_hash` (`evaluation/runners/retrieval_runner.py:compute_code_tree_hash`), which hashes executable source, evaluation runners/metrics/report, `pyproject.toml`, and `uv.lock` while excluding documentation and generated result files. See [`evaluation/datasets/benchmark_v2/datasheet.md`](../evaluation/datasets/benchmark_v2/datasheet.md) and [`evaluation/datasets/benchmark_v3/datasheet.md`](../evaluation/datasets/benchmark_v3/datasheet.md).

## Abstention Trade-Off Analysis (Validation Split Only)

Before committing `16a476a`, validation-only profiling on `benchmark_v3` (`n=57` answerable, `n=13` unanswerable/ambiguous, locked `test` split untouched) showed:
- Off-domain unanswerables score low (`capital city of Mongolia`: dense `0.4313`, BM25 `3.82`; `sourdough baguette`: dense `0.5618`, BM25 `6.02`).
- Adjacent entity-sharing unanswerables score higher than answerable p10 (`dense=0.6784`, `bm25=10.21`), e.g. `RPB-204 molar mass` (`dense=0.7297`, `bm25=24.93`) and `Kestrel Enterprise Platinum price` (`dense=0.7308`, `bm25=21.49`).
- Threshold sweep on validation:
  - `min_dense=0.58, min_bm25=5.0` (kept): `F1=0.3529`, `P=0.7500`, `R=0.2308`, `1` answerable lost.
  - `min_dense=0.65, min_bm25=9.0`: `F1=0.5217`, `P=0.6000`, `R=0.4615`, `4` answerables lost.
  - `min_dense=0.70, min_bm25=9.0`: `F1=0.6207`, `P=0.5625`, `R=0.6923`, `7` answerables lost (~12% recall loss).
- **Decision:** Keep conservative `min_dense=0.58, min_bm25=5.0` rather than raising thresholds to inflate retrieval F1 at the expense of answerable recall. Adjacent entity-sharing unanswerables require generation-stage abstention plus human-calibrated entailment verification.

## Generated Results (Commit `16a476a`, Code Tree `929eda2b29465448`, Config `f35c09732e790458`)

Environment: `Windows-10-10.0.26300-SP0`, Python `3.11.9`, 12 CPUs, `concurrency=1`, `warmup_excluded=True`, `latency_trials=3`, `model_cache_state=warm_after_ingestion_and_warmup_query`, retrieval-only latency (`llm_included=False`, `web_fetch_included=False`).

- **`smoke_v1` (`7fa456e4718b0e42`, 4 docs / 6 cases / 4 chunks):**
  - `hybrid`: Recall@1 `1.0000`, Recall@5 `1.0000`, MRR `1.0000`, nDCG@5 `1.0000`, Abstention F1 `1.0000`, p50/p95/p99 `14.55/20.89/23.43 ms` (p95 std `2.53 ms`).
- **`benchmark_v2` Validation (`eab4d6196f431624`, 76 docs / 156 cases / 104 chunks, `n=66` ans, `10` unans):**
  - `bm25`: Recall@1 `0.8864`, Recall@5 `0.9848`, MRR `0.9583`, nDCG@5 `0.9638`, Abstention F1 `0.3333`, p50/p95/p99 `0.40/0.69/0.88 ms`.
  - `dense`: Recall@1 `0.8561`, Recall@5 `0.9697`, MRR `0.9416`, nDCG@5 `0.9461`, Abstention F1 `0.4615`, p50/p95/p99 `16.98/22.45/25.31 ms`.
  - `hybrid`: Recall@1 `0.8864`, Recall@5 `1.0000`, MRR `0.9659`, nDCG@5 `0.9746`, Abstention F1 `0.4615`, p50/p95/p99 `16.89/22.32/23.51 ms` (p95 std `0.57 ms`).
  - `hybrid_rerank`: Recall@1 `0.9091`, Recall@5 `1.0000`, MRR `0.9773`, nDCG@5 `0.9842`, Abstention F1 `0.4615`, p50/p95/p99 `19.06/26.36/30.21 ms` (p95 std `0.46 ms`).
  - Paired `rerank_vs_hybrid_mrr`: `+0.0114`, 95% CI `[-0.0303, +0.0568]` (inconclusive).
- **`benchmark_v2` Locked Test (`eab4d6196f431624`, 76 docs / 156 cases / 104 chunks, `n=65` ans, `9` unans):**
  - `hybrid`: Recall@1 `0.8846`, Recall@5 `1.0000`, MRR `0.9769`, nDCG@5 `0.9805`, Abstention F1 `0.5000`, p50/p95/p99 `17.37/21.64/23.53 ms` (p95 std `0.72 ms`).
- **`benchmark_v3` Validation (`3e1c90539df71f5a`, 50 docs / 162 cases / 152 chunks / `empty_or_ocr_pending=6`, `n=57` ans, `13` unans):**
  - `bm25`: Recall@1 `0.8421`, Recall@5 `0.9474`, MRR `0.9070`, nDCG@5 `0.9158`, Abstention F1 `0.0000`, p50/p95/p99 `0.32/0.61/0.72 ms`.
  - `dense`: Recall@1 `0.8070`, Recall@5 `0.9298`, MRR `0.8877`, nDCG@5 `0.8960`, Abstention F1 `0.2500`, p50/p95/p99 `15.78/20.13/21.34 ms`.
  - `hybrid`: Recall@1 `0.8596`, Recall@5 `0.9474`, MRR `0.9181`, nDCG@5 `0.9242`, Abstention F1 `0.2500`, p50/p95/p99 `15.66/19.53/20.79 ms` (p95 std `0.81 ms`).
  - `hybrid_rerank`: Recall@1 `0.8596`, Recall@5 `0.9474`, MRR `0.9211`, nDCG@5 `0.9279`, Abstention F1 `0.2500`, p50/p95/p99 `17.60/27.62/43.76 ms` (p95 std `2.72 ms`).
  - Paired `rerank_vs_hybrid_mrr`: `+0.0029`, 95% CI `[-0.0263, +0.0292]` (inconclusive -> reranker remains disabled by default).
  - Web verification (`mocked_search_and_http_boundary_no_oracle_ids`): temporal accuracy `1.0000`, conflict precision/recall/F1 `1.0000`/`0.8000`/`0.8889`, date coverage `0.5556`, authoritative rate `0.4444`.
- **`benchmark_v3` Locked Test (`3e1c90539df71f5a`, 50 docs / 162 cases / 152 chunks / `empty_or_ocr_pending=6`, `n=57` ans, `13` unans):**
  - `bm25`: Recall@1 `0.8333`, Recall@5 `0.9474`, MRR `0.8991`, nDCG@5 `0.9101`, Abstention F1 `0.3750`, p50/p95/p99 `0.24/0.52/0.64 ms`.
  - `dense`: Recall@1 `0.8246`, Recall@5 `0.9298`, MRR `0.8801`, nDCG@5 `0.8941`, Abstention F1 `0.1250`, p50/p95/p99 `14.79/17.32/19.26 ms`.
  - `hybrid`: Recall@1 `0.8333`, Recall@5 `0.9474`, MRR `0.9035`, nDCG@5 `0.9128`, Abstention F1 `0.3333`, p50/p95/p99 `14.77/18.05/19.17 ms` (p95 std `0.57 ms`).
  - All paired test ablations overlap zero.
- **Generation Quality:** `not_run` (no LLM API credentials or reachable Ollama instance in this environment).
- **Human Claim-Entailment Calibration:** `not_run` (`0/14` rows human-labelled in `evaluation/calibration/unlabelled_candidates.jsonl`; no synthetic or model-generated labels substituted).

## Reproducing

```powershell
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/smoke_v1 --split smoke --latency-trials 3
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v2 --split validation --with-reranker --latency-trials 3
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v2 --split test --latency-trials 3
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v3 --split validation --with-reranker --latency-trials 3
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v3 --split test --latency-trials 3
uv run python -m evaluation.report --check-readme
# Live generation evaluation (requires KR_GEMINI_API_KEY, KR_OPENROUTER_API_KEY, KR_NVIDIA_API_KEY, or running Ollama):
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v3 --split validation --run-generation --provider gemini
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v3 --split test --run-generation --provider gemini
```
