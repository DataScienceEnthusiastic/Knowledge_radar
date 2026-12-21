# Knowledge Radar Evaluation Report

Generated automatically from saved evaluation JSON artifacts. Do not hand-edit numbers.

## Run Metadata

- Timestamp (UTC): `2026-12-21T16:41:41.794131+00:00`
- Git commit: `16a476a`
- Code tree hash: `929eda2b29465448`
- Dataset: `benchmark_v3` (hash: `3e1c90539df71f5a`)
- Dataset type: `synthetic_real_format_benchmark`
- Split: `test`
- Config hash: `f35c09732e790458`
- Embedding model: `BAAI/bge-small-en-v1.5` (`fastembed-1`)
- Reranker model: `disabled`
- LLM called during retrieval run: `False`
- Environment: `Windows-10-10.0.26300-SP0` | Python `3.11.9` | CPUs `12` | concurrency `1` | trials `3` | warmup excluded `True` | model state `warm_after_ingestion_and_warmup_query`
- Latency scope: retrieval-only (`llm_included=False`, `web_fetch_included=False`)

## Dataset Counts

- Documents: `50`
- Cases: `162`
- Conversation cases: `18`
- Tenant isolation cases: `8`
- Splits: `{"validation": 81, "test": 81}`
- Categories: `{"table": 16, "ocr_degraded": 16, "exact_identifier": 14, "long_doc_late_evidence": 10, "same_filename": 4, "negation": 10, "semantic": 12, "multi_hop": 6, "comparison": 6, "temporal": 20, "unanswerable": 18, "ambiguous": 8, "security_injection": 22}`

## Ingestion

- Success rate: `1.0000` (50/50, chunks=152, empty_or_ocr_pending=6)
- Total ingestion time: `13191.93 ms`

## Retrieval & Abstention (95% Bootstrap CI)

| Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Chunk Hit@5 | Abstention F1 | Latency p50/p95/p99 (ms) | p95 std (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.8333 [0.7456, 0.9211] (n=57) | 0.9474 [0.8772, 1.0000] (n=57) | 0.8991 [0.8289, 0.9561] (n=57) | 0.9101 [0.8434, 0.9671] (n=57) | 0.9474 [0.8772, 1.0000] (n=57) | 0.3750 | 0.24/0.52/0.64 | 0.07 |
| `dense` | 0.8246 [0.7366, 0.9211] (n=57) | 0.9298 [0.8596, 0.9825] (n=57) | 0.8801 [0.8041, 0.9532] (n=57) | 0.8941 [0.8241, 0.9586] (n=57) | 0.9298 [0.8596, 0.9825] (n=57) | 0.1250 | 14.79/17.32/19.26 | 0.19 |
| `hybrid` | 0.8333 [0.7456, 0.9211] (n=57) | 0.9474 [0.8772, 1.0000] (n=57) | 0.9035 [0.8333, 0.9649] (n=57) | 0.9128 [0.8473, 0.9676] (n=57) | 0.9474 [0.8772, 1.0000] (n=57) | 0.3333 | 14.77/18.05/19.17 | 0.57 |

### Hybrid Per-Category Recall@5

| Category | Recall@5 (95% CI) |
| :--- | :---: |
| `comparison` | 1.0000 [1.0000, 1.0000] (n=3) |
| `exact_identifier` | 1.0000 [1.0000, 1.0000] (n=7) |
| `long_doc_late_evidence` | 1.0000 [1.0000, 1.0000] (n=5) |
| `multi_hop` | 1.0000 [1.0000, 1.0000] (n=3) |
| `negation` | 1.0000 [1.0000, 1.0000] (n=5) |
| `ocr_degraded` | 1.0000 [1.0000, 1.0000] (n=8) |
| `same_filename` | 1.0000 [1.0000, 1.0000] (n=2) |
| `semantic` | 1.0000 [1.0000, 1.0000] (n=6) |
| `table` | 1.0000 [1.0000, 1.0000] (n=8) |
| `temporal` | 0.7000 [0.4000, 1.0000] (n=10) |

## Paired Ablations

- `hybrid_vs_bm25_recall5`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_bm25_mrr`: mean diff `+0.0044`, 95% CI `[+0.0000, +0.0132]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_recall5`: mean diff `+0.0175`, 95% CI `[+0.0000, +0.0526]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_mrr`: mean diff `+0.0234`, 95% CI `[-0.0263, +0.0732]` — inconclusive (CI includes 0)

## Web Verification

- Fixture mode: `mocked_search_and_http_boundary_no_oracle_ids`
- Temporal intent accuracy: `1.0000` (F1 `1.0000`)
- Conflict detection precision/recall/F1: `1.0000` / `0.8000` / `0.8889`
- Source date coverage: `0.5556`
- Authoritative source rate: `0.4444`

## Generation Quality

- Status: `not_run` — Skipped (pass --run-generation with valid LLM API credentials or Ollama).
- No extractive sentence-copy baseline is reported as LLM quality.

## Limitations

- Synthetic evaluation sets are suitable for pipeline verification and regression checks, not real-world accuracy claims.
- Retrieval latency reflects a small local corpus in SQLite + NumPy exact search, not multi-tenant production scale.
- Unless generation evaluation reports `status=completed` with a live model, end-to-end answer faithfulness and citation behavior remain unmeasured.
- Human calibration against labelled claim entailment samples has not been performed.
