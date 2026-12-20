# Knowledge Radar Evaluation Report

Generated automatically from saved evaluation JSON artifacts. Do not hand-edit numbers.

## Run Metadata

- Timestamp (UTC): `2026-12-20T13:04:55.877490+00:00`
- Git commit: `724961e`
- Dataset: `benchmark_v2` (hash: `497ec067c9fd1547`)
- Dataset type: `synthetic_engineering_benchmark`
- Split: `validation`
- Config hash: `228ae43a426a6617`
- Embedding model: `BAAI/bge-small-en-v1.5` (`fastembed-1`)
- Reranker model: `Xenova/ms-marco-MiniLM-L-6-v2`
- LLM called during retrieval run: `False`

## Dataset Counts

- Documents: `63`
- Cases: `129`
- Splits: `{"test": 63, "validation": 66}`
- Categories: `{"keyword-heavy": 20, "entity-specific": 15, "factual": 20, "semantic": 20, "multi-hop": 15, "comparison": 15, "temporal": 15, "table": 1, "ocr_degraded": 1, "security_injection": 1, "ambiguous": 1, "unanswerable": 4, "exact_identifier": 1}`

## Ingestion

- Success rate: `1.0000` (63/63)
- Total ingestion time: `5009.75 ms`

## Retrieval & Abstention (95% Bootstrap CI)

| Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Chunk Hit@5 | Abstention F1 | Latency p50/p95/p99 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.8790 [0.8063, 0.9435] (n=62) | 0.9839 [0.9516, 1.0000] (n=62) | 0.9586 [0.9145, 0.9919] (n=62) | 0.9626 [0.9210, 0.9940] (n=62) | 0.9839 [0.9516, 1.0000] (n=62) | 0.5000 | 0.13/0.19/20.88 |
| `dense` | 0.8468 [0.7661, 0.9194] (n=62) | 0.9839 [0.9516, 1.0000] (n=62) | 0.9395 [0.8911, 0.9839] (n=62) | 0.9496 [0.9101, 0.9855] (n=62) | 0.9839 [0.9516, 1.0000] (n=62) | 0.5000 | 9.90/13.79/14.31 |
| `hybrid` | 0.8790 [0.8065, 0.9435] (n=62) | 1.0000 [1.0000, 1.0000] (n=62) | 0.9651 [0.9301, 0.9919] (n=62) | 0.9741 [0.9482, 0.9940] (n=62) | 1.0000 [1.0000, 1.0000] (n=62) | 0.5000 | 10.66/14.06/15.31 |
| `hybrid_rerank` | 0.9032 [0.8306, 0.9597] (n=62) | 1.0000 [1.0000, 1.0000] (n=62) | 0.9758 [0.9435, 1.0000] (n=62) | 0.9831 [0.9603, 1.0000] (n=62) | 1.0000 [1.0000, 1.0000] (n=62) | 0.5000 | 13.81/21.92/34.50 |

## Paired Ablations

- `hybrid_vs_bm25_recall5`: mean diff `+0.0161`, 95% CI `[+0.0000, +0.0484]` — inconclusive (CI includes 0)
- `hybrid_vs_bm25_mrr`: mean diff `+0.0065`, 95% CI `[-0.0204, +0.0349]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_recall5`: mean diff `+0.0161`, 95% CI `[+0.0000, +0.0484]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_mrr`: mean diff `+0.0255`, 95% CI `[-0.0161, +0.0699]` — inconclusive (CI includes 0)
- `rerank_vs_hybrid_recall5`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)
- `rerank_vs_hybrid_mrr`: mean diff `+0.0108`, 95% CI `[-0.0323, +0.0538]` — inconclusive (CI includes 0)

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
