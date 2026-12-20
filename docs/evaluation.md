# Evaluation Methodology & Results

## Pipeline Parity

Evaluation runners (`evaluation/runners/`) import and run the production `build_container`, `IngestionService`, `HybridRetriever`, `WebVerifier`, `classify_temporal_intent`, `compare_claim_texts`, and `QueryService`. No evaluation-only retriever, oracle snapshot ID, or extractive sentence-copy baseline is used for quality claims.

## Datasets

| Dataset | Type | Docs | Cases | Splits | Intended Use |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `evaluation/datasets/smoke_v1` | `synthetic_smoke` | 4 | 6 | `smoke: 6` | CI and pipeline sanity only |
| `evaluation/datasets/benchmark_v2` | `synthetic_engineering_benchmark` | 63 | 129 | `validation: 66`, `test: 63` | Leakage-free ablation & regression (NOT real-world benchmark) |

`benchmark_v2` uses union-find connected-component splitting across co-referenced documents and `doc_kr_*` policy documents so validation and test share zero documents and zero near-duplicate queries (verified by `evaluation/datasets/validate.py`). See [`evaluation/datasets/benchmark_v2/datasheet.md`](../evaluation/datasets/benchmark_v2/datasheet.md).

## Threshold Calibration (Validation Split Only)

Before freezing config `228ae43a426a6617`, score distributions for `BAAI/bge-small-en-v1.5` on `benchmark_v2` validation showed:
- Answerable lowest dense score: `0.6011` (`p5=0.6816`, `p10=0.6956`); lowest BM25: `7.2497`.
- Unanswerable/ambiguous: `v2_val_unans_01` (`0.4077`, BM25 `1.49`), `v2_val_unans_02` (`0.6137`, BM25 `7.00`), `v2_val_amb_01` (`0.6042`, BM25 `8.08`).

Settings were frozen to `min_dense_score=0.58`, `min_bm25_score=5.0`, `reranker_enabled=false`. Topically adjacent unanswerable queries remain above lexical/cosine floors and must be caught at the LLM abstention stage.

## Latest Generated Results

Copied strictly from `evaluation/results/latest_validation_report.md` and `evaluation/results/latest_test_report.md`:

- **Validation (`benchmark_v2`, `n=62` answerable, `n=3` unanswerable/ambiguous, hash `497ec067c9fd1547`):**
  - `bm25`: Recall@1 `0.8790`, Recall@5 `0.9839`, MRR `0.9586`, nDCG@5 `0.9626`, Abstention F1 `0.5000`, p50/p95/p99 `0.13/0.19/20.88 ms`
  - `dense`: Recall@1 `0.8468`, Recall@5 `0.9839`, MRR `0.9395`, nDCG@5 `0.9496`, Abstention F1 `0.5000`, p50/p95/p99 `9.90/13.79/14.31 ms`
  - `hybrid`: Recall@1 `0.8790`, Recall@5 `1.0000`, MRR `0.9651`, nDCG@5 `0.9741`, Abstention F1 `0.5000`, p50/p95/p99 `10.66/14.06/15.31 ms`
  - `hybrid_rerank` (`Xenova/ms-marco-MiniLM-L-6-v2`): Recall@1 `0.9032`, Recall@5 `1.0000`, MRR `0.9758`, nDCG@5 `0.9831`, Abstention F1 `0.5000`, p50/p95/p99 `13.81/21.92/34.50 ms`
  - Paired `rerank_vs_hybrid_mrr`: `+0.0108`, 95% CI `[-0.0323, +0.0538]` (inconclusive -> reranker kept off by default).
- **Locked Test (`benchmark_v2`, `n=61` answerable, `n=2` unanswerable, hash `497ec067c9fd1547`):**
  - `bm25`: Recall@1 `0.8770`, Recall@5 `1.0000`, MRR `0.9754`, nDCG@5 `0.9785`, Abstention F1 `1.0000`, p50/p95/p99 `0.18/0.28/31.61 ms`
  - `dense`: Recall@1 `0.8607`, Recall@5 `1.0000`, MRR `0.9527`, nDCG@5 `0.9603`, Abstention F1 `1.0000`, p50/p95/p99 `12.75/16.14/17.06 ms`
  - `hybrid`: Recall@1 `0.8770`, Recall@5 `1.0000`, MRR `0.9754`, nDCG@5 `0.9805`, Abstention F1 `1.0000`, p50/p95/p99 `13.13/15.85/17.98 ms`
  - Paired ablations on `test` are inconclusive (all 95% CIs include 0).
- **Web Verification Fixture:** `mocked_search_and_http_boundary_no_oracle_ids`; temporal accuracy `1.0000`, conflict F1 `1.0000` (small fixture: 3 pages, 8 temporal cases, 5 conflict cases).
- **Generation Quality:** `not_run` (no LLM API credentials or reachable Ollama instance during execution).

## Reproducing

```powershell
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/smoke_v1 --split smoke
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v2 --split validation --with-reranker
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v2 --split test
# Add --run-generation when KR_GEMINI_API_KEY (or another provider key / Ollama) is set.
```
