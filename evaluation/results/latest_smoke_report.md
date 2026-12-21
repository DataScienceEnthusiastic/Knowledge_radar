# Knowledge Radar Evaluation Report

Generated automatically from saved evaluation JSON artifacts. Do not hand-edit numbers.

## Run Metadata

- Timestamp (UTC): `2026-12-21T15:53:05.194301+00:00`
- Git commit: `dd30c7e`
- Dataset: `smoke_v1` (hash: `7fa456e4718b0e42`)
- Dataset type: `synthetic_smoke`
- Split: `smoke`
- Config hash: `67d47362924e6c73`
- Embedding model: `BAAI/bge-small-en-v1.5` (`fastembed-1`)
- Reranker model: `disabled`
- LLM called during retrieval run: `False`
- Environment: `Windows-10-10.0.26300-SP0` | Python `3.11.9` | CPUs `12` | model state `warm_after_ingestion`
- Latency scope: retrieval-only (`llm_included=False`, `web_fetch_included=False`)

## Dataset Counts

- Documents: `4`
- Cases: `6`
- Splits: `{"smoke": 6}`
- Categories: `{"factual": 1, "exact_identifier": 1, "table": 1, "semantic": 1, "unanswerable": 1, "security_injection": 1}`

## Ingestion

- Success rate: `1.0000` (4/4, chunks=4)
- Total ingestion time: `1501.32 ms`

## Retrieval & Abstention (95% Bootstrap CI)

| Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Chunk Hit@5 | Abstention F1 | Latency p50/p95/p99 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.5000 [0.0000, 1.0000] (n=4) | 0.5000 [0.0000, 1.0000] (n=4) | 0.5000 [0.0000, 1.0000] (n=4) | 0.5000 [0.0000, 1.0000] (n=4) | 0.5000 [0.0000, 1.0000] (n=4) | 0.5000 | 0.14/1.25/1.47 |
| `dense` | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 | 12.82/16.58/17.29 |
| `hybrid` | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 | 12.89/16.45/17.09 |

## Paired Ablations

- `hybrid_vs_bm25_recall5`: mean diff `+0.5000`, 95% CI `[+0.0000, +1.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_bm25_mrr`: mean diff `+0.5000`, 95% CI `[+0.0000, +1.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_recall5`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_mrr`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)

## Web Verification

- Fixture mode: `mocked_search_and_http_boundary_no_oracle_ids`
- Temporal intent accuracy: `1.0000` (F1 `1.0000`)
- Conflict detection precision/recall/F1: `1.0000` / `1.0000` / `1.0000`
- Source date coverage: `1.0000`
- Authoritative source rate: `0.5000`

## Generation Quality

- Status: `not_run` — Skipped (pass --run-generation with valid LLM API credentials or Ollama).
- No extractive sentence-copy baseline is reported as LLM quality.

## Limitations

- Synthetic evaluation sets are suitable for pipeline verification and regression checks, not real-world accuracy claims.
- Retrieval latency reflects a small local corpus in SQLite + NumPy exact search, not multi-tenant production scale.
- Unless generation evaluation reports `status=completed` with a live model, end-to-end answer faithfulness and citation behavior remain unmeasured.
- Human calibration against labelled claim entailment samples has not been performed.
