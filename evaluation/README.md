# Evaluation Subsystem

Evaluation uses the exact same `src/knowledge_radar` services as FastAPI and Streamlit:
- `evaluation/datasets/validate.py` — schema validation, SHA-256 dataset hash, exact count checks, and cross-split source/query leakage detection.
- `evaluation/metrics.py` — Recall@k, Precision@k, MRR, nDCG@k, binary classification metrics, citation precision/recall/invalid rate, required/forbidden fact recall, p50/p95/p99 latency, bootstrap CIs, and paired bootstrap differences.
- `evaluation/runners/retrieval_runner.py` — indexes documents via `IngestionService` and ablates `HybridRetriever` (`bm25`, `dense`, `hybrid`, optional `hybrid_rerank`).
- `evaluation/runners/web_runner.py` — evaluates temporal-intent classification, `WebVerifier`, and `compare_claim_texts` mocking strictly at the `SearchProvider`/`HTTPFetcher` boundary (no oracle snapshot IDs).
- `evaluation/runners/generation_runner.py` — calls `QueryService` with a real configured LLM provider (or reports `status: "not_run"` honestly when credentials are unavailable).
- `evaluation/report.py` — generates Markdown reports strictly from saved JSON result files.

Run:
```powershell
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/smoke_v1 --split smoke
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v2 --split validation --with-reranker
uv run python scripts/run_evaluation.py --dataset-dir evaluation/datasets/benchmark_v2 --split test
```
