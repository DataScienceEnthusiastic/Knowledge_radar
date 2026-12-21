# Evaluation Methodology & Results

## Pipeline Parity

Evaluation runners (`evaluation/runners/`) import and call the production `build_container`, `IngestionService`, `HybridRetriever`, `WebVerifier`, `classify_temporal_intent`, `compare_claim_texts`, and `QueryService`. No evaluation-only retriever, oracle snapshot ID, or extractive sentence-copy baseline is used for quality claims.

## Datasets

| Dataset | Type | Docs | Cases | Splits | Intended Use |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `evaluation/datasets/smoke_v1` | `synthetic_smoke` | 4 | 6 | `smoke: 6` | CI and pipeline sanity only |
| `evaluation/datasets/benchmark_v2` (v2.1.0) | `synthetic_engineering_benchmark` | 76 | 156 | `validation: 79`, `test: 77` | Leakage-free ablation & regression (NOT real-world corpus) |

Dataset hashes use LF-normalized text hashing (`evaluation/datasets/validate.py:compute_dataset_hash`) so Windows CRLF and Linux LF checkouts produce identical hashes. `benchmark_v2` enforces zero document overlap and zero near-duplicate query leakage (4-shingle Jaccard >= 0.85) between `validation` and `test`. See [`evaluation/datasets/benchmark_v2/datasheet.md`](../evaluation/datasets/benchmark_v2/datasheet.md).

## Abstention Calibration (Validation Split Only)

Before committing `dd30c7e`, score distributions for `BAAI/bge-small-en-v1.5` on `benchmark_v2` validation (`n=66` answerable, `n=10` unanswerable/ambiguous) showed:
- Answerable lowest dense: `0.6011` (`q076`, BM25 `13.36`); lowest BM25: `7.9459` (`q053`, dense `0.7545`).
- Unanswerable/ambiguous ranged from off-domain (`0.4077` / BM25 `1.85`, `0.4486` / BM25 `5.44`) to topically adjacent queries mentioning real corpus entities (`0.7136` / BM25 `12.15` for `"NVLink Generation 5 optical transceiver spec"`).

Validation sweep comparison:
- `d=0.58, b=5.0 (and)`: `0/66` answerables rejected, `1/10` unanswerables caught (`F1=0.182`).
- `d=0.58, b=5.0 (or)`: `0/66` answerables rejected, `4/10` unanswerables caught (`F1=0.571`), risks rejecting pure zero-lexical-overlap paraphrases.
- `d=0.58, b=8.0 (or)`: `1/66` answerables rejected (`q053`), `6/10` unanswerables caught (`F1=0.706`).
- **Selected hybrid gate:** require `top_rrf >= 0.015`, `top_dense >= min_dense_score` unless `top_bm25 >= min_bm25_score * 2`, and `top_bm25 >= min_bm25_score` unless `top_dense >= min(0.95, min_dense_score + 0.14)`. Preserves `66/66` validation answerables and catches `3/10` unanswerables/ambiguous at retrieval time (`F1=0.4615` vs `0.1818` prior `and` gate). Topically adjacent unanswerables remain a generation-stage abstention + entailment verification problem.

## Generated Results (Commit `dd30c7e`, Config `67d47362924e6c73`)

Environment: `Windows-10-10.0.26300-SP0`, Python `3.11.9`, 12 CPUs, `model_cache_state=warm_after_ingestion`, retrieval-only latency (`llm_included=False`, `web_fetch_included=False`).

- **`smoke_v1` (`7fa456e4718b0e42`, 4 docs / 6 cases):** `hybrid` Recall@5 `1.0000`, MRR `1.0000`, Abstention F1 `1.0000`, p50/p95/p99 `12.89/16.45/17.09 ms`.
- **`benchmark_v2` Validation (`eab4d6196f431624`, `n=66` answerable, `n=10` unanswerable/ambiguous, 104 chunks):**
  - `bm25`: Recall@1 `0.8864`, Recall@5 `0.9848`, MRR `0.9583`, nDCG@5 `0.9638`, Chunk Hit@5 `0.9848`, Abstention F1 `0.3333`, p50/p95/p99 `0.39/0.68/8.14 ms`
  - `dense`: Recall@1 `0.8561`, Recall@5 `0.9697`, MRR `0.9416`, nDCG@5 `0.9461`, Chunk Hit@5 `0.9697`, Abstention F1 `0.4615`, p50/p95/p99 `15.41/19.43/20.81 ms`
  - `hybrid`: Recall@1 `0.8864`, Recall@5 `1.0000`, MRR `0.9659`, nDCG@5 `0.9746`, Chunk Hit@5 `1.0000`, Abstention F1 `0.4615`, p50/p95/p99 `16.41/20.68/25.04 ms`
  - `hybrid_rerank` (`Xenova/ms-marco-MiniLM-L-6-v2`): Recall@1 `0.9091`, Recall@5 `1.0000`, MRR `0.9773`, nDCG@5 `0.9842`, Chunk Hit@5 `1.0000`, Abstention F1 `0.4615`, p50/p95/p99 `21.46/40.05/71.08 ms`
  - Paired `rerank_vs_hybrid_mrr`: `+0.0114`, 95% CI `[-0.0303, +0.0568]` (inconclusive -> reranker kept off by default).
- **`benchmark_v2` Locked Test (`eab4d6196f431624`, `n=65` answerable, `n=9` unanswerable/ambiguous, 104 chunks):**
  - `bm25`: Recall@1 `0.8846`, Recall@5 `1.0000`, MRR `0.9769`, nDCG@5 `0.9794`, Chunk Hit@5 `1.0000`, Abstention F1 `0.5000`, p50/p95/p99 `0.67/1.01/13.22 ms`
  - `dense`: Recall@1 `0.8692`, Recall@5 `1.0000`, MRR `0.9536`, nDCG@5 `0.9610`, Chunk Hit@5 `1.0000`, Abstention F1 `0.3636`, p50/p95/p99 `21.10/36.98/41.86 ms`
  - `hybrid`: Recall@1 `0.8846`, Recall@5 `1.0000`, MRR `0.9769`, nDCG@5 `0.9805`, Chunk Hit@5 `1.0000`, Abstention F1 `0.5000`, p50/p95/p99 `18.28/25.01/26.46 ms`
  - All paired test ablations overlap zero (`hybrid_vs_dense_mrr`: `+0.0233`, CI `[-0.0103, +0.0621]`).
- **Web Verification Fixture (`mocked_search_and_http_boundary_no_oracle_ids`):** temporal accuracy `1.0000` (F1 `1.0000`, 13 cases), conflict detection F1 `1.0000` (7 cases), source date coverage `0.9091`, authoritative source rate `0.3636`.
- **Generation Quality:** `not_run` (no LLM API credentials or reachable Ollama instance in this environment). Generation runner uses stable document identity (`original_filename` / `canonical_url` / `logical_source_key` / `document_id`), never display title, and is unit-tested with `FakeLLMClient` only (not quality evidence).

## Reproducing

```powershell
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/smoke_v1 --split smoke
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v2 --split validation --with-reranker
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v2 --split test
uv run python -m evaluation.report --check-readme
# Live generation evaluation (requires KR_GEMINI_API_KEY, KR_OPENROUTER_API_KEY, KR_NVIDIA_API_KEY, or running Ollama):
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v2 --split test --run-generation --provider gemini
```
