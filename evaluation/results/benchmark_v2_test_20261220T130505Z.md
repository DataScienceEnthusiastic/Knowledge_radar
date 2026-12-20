# Knowledge Radar Evaluation Report

Generated automatically from saved evaluation JSON artifacts. Do not hand-edit numbers.

## Run Metadata

- Timestamp (UTC): `2026-12-20T13:05:05.512663+00:00`
- Git commit: `724961e`
- Dataset: `benchmark_v2` (hash: `497ec067c9fd1547`)
- Dataset type: `synthetic_engineering_benchmark`
- Split: `test`
- Config hash: `228ae43a426a6617`
- Embedding model: `BAAI/bge-small-en-v1.5` (`fastembed-1`)
- Reranker model: `disabled`
- LLM called during retrieval run: `False`

## Dataset Counts

- Documents: `63`
- Cases: `129`
- Splits: `{"test": 63, "validation": 66}`
- Categories: `{"keyword-heavy": 20, "entity-specific": 15, "factual": 20, "semantic": 20, "multi-hop": 15, "comparison": 15, "temporal": 15, "table": 1, "ocr_degraded": 1, "security_injection": 1, "ambiguous": 1, "unanswerable": 4, "exact_identifier": 1}`

## Ingestion

- Success rate: `1.0000` (63/63)
- Total ingestion time: `5867.03 ms`

## Retrieval & Abstention (95% Bootstrap CI)

| Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Chunk Hit@5 | Abstention F1 | Latency p50/p95/p99 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.8770 [0.8033, 0.9346] (n=61) | 1.0000 [1.0000, 1.0000] (n=61) | 0.9754 [0.9426, 1.0000] (n=61) | 0.9785 [0.9563, 0.9974] (n=61) | 1.0000 [1.0000, 1.0000] (n=61) | 1.0000 | 0.18/0.28/31.61 |
| `dense` | 0.8607 [0.7787, 0.9344] (n=61) | 1.0000 [1.0000, 1.0000] (n=61) | 0.9527 [0.9035, 0.9891] (n=61) | 0.9603 [0.9237, 0.9892] (n=61) | 1.0000 [1.0000, 1.0000] (n=61) | 1.0000 | 12.75/16.14/17.06 |
| `hybrid` | 0.8770 [0.8033, 0.9346] (n=61) | 1.0000 [1.0000, 1.0000] (n=61) | 0.9754 [0.9426, 1.0000] (n=61) | 0.9805 [0.9576, 0.9987] (n=61) | 1.0000 [1.0000, 1.0000] (n=61) | 1.0000 | 13.13/15.85/17.98 |

## Paired Ablations

- `hybrid_vs_bm25_recall5`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_bm25_mrr`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_recall5`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_mrr`: mean diff `+0.0227`, 95% CI `[-0.0115, +0.0631]` — inconclusive (CI includes 0)

## Web Verification

- Fixture mode: `mocked_search_and_http_boundary_no_oracle_ids`
- Temporal intent accuracy: `1.0000` (F1 `1.0000`)
- Conflict detection precision/recall/F1: `1.0000` / `1.0000` / `1.0000`
- Source date coverage: `1.0000`
- Authoritative source rate: `1.0000`

## Generation Quality

- Status: `not_run` — Skipped (pass --run-generation with valid LLM API credentials or Ollama).
- No extractive sentence-copy baseline is reported as LLM quality.

## Limitations

- Synthetic evaluation sets are suitable for pipeline verification and regression checks, not real-world accuracy claims.
- Unless generation evaluation reports `status=completed` with a live model, end-to-end answer faithfulness and citation behavior remain unmeasured.
- Human calibration against labelled claim entailment samples has not been performed.
