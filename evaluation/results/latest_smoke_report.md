# Knowledge Radar Evaluation Report

Generated automatically from saved evaluation JSON artifacts. Do not hand-edit numbers.

## Run Metadata

- Timestamp (UTC): `2026-12-21T17:59:18.341054+00:00`
- Git commit: `da32fcf`
- Code tree hash: `b5499b112eb36f04`
- Release tree hash: `3939703975ec2a67`
- Dataset: `smoke_v1` (hash: `7fa456e4718b0e42`)
- Dataset type: `synthetic_smoke`
- Corpus mode: `shared_corpus` (indexed docs: `4`)
- Split: `smoke`
- Config hash: `f35c09732e790458`
- Embedding model: `BAAI/bge-small-en-v1.5` (`fastembed-1`)
- Reranker model: `disabled`
- Web-only cases excluded from local retrieval: `0`
- LLM called during retrieval run: `False`
- Environment: `Windows-10-10.0.26300-SP0` | Python `3.11.9` | CPUs `12` | concurrency `1` | trials `3` | warmup excluded `True` | Tesseract `unavailable`
- Latency scope: retrieval-only (`llm_included=False`, `web_fetch_included=False`)

## Dataset Counts

- Documents: `4`
- Cases: `6`
- Conversation cases: `0`
- Tenant isolation cases: `0`
- Splits: `{"smoke": 6}`
- Categories: `{"factual": 1, "exact_identifier": 1, "table": 1, "semantic": 1, "unanswerable": 1, "security_injection": 1}`

## Ingestion

- Success rate: `1.0000` (4/4, chunks=4, empty_or_ocr_pending=0)
- Total ingestion time: `1486.75 ms`

## Binary OCR & Visual Chart Evaluation

- OCR status: `not_applicable` — not executed (pending binary docs: `0`)

## Temporal Routing (Separated from Local Retrieval)

- Status: `not_applicable` — Dataset lacks explicit requires_web/expected_temporal_intent schema.

## Retrieval & Abstention (95% Bootstrap CI)

| Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Chunk Hit@5 | Abstention F1 | Latency p50/p95/p99 (ms) | p95 std (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.5000 [0.0000, 1.0000] (n=4) | 0.5000 [0.0000, 1.0000] (n=4) | 0.5000 [0.0000, 1.0000] (n=4) | 0.5000 [0.0000, 1.0000] (n=4) | 0.5000 [0.0000, 1.0000] (n=4) | 0.5000 | 0.13/0.30/0.33 | 0.08 |
| `dense` | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 | 13.52/16.70/17.04 | 0.70 |
| `hybrid` | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 [1.0000, 1.0000] (n=4) | 1.0000 | 13.36/16.78/17.10 | 0.30 |

### Hybrid Per-Category Recall@5

| Category | Recall@5 (95% CI) |
| :--- | :---: |
| `exact_identifier` | 1.0000 [1.0000, 1.0000] (n=1) |
| `factual` | 1.0000 [1.0000, 1.0000] (n=1) |
| `semantic` | 1.0000 [1.0000, 1.0000] (n=1) |
| `table` | 1.0000 [1.0000, 1.0000] (n=1) |

## Paired Ablations

- `hybrid_vs_bm25_recall5`: mean diff `+0.5000`, 95% CI `[+0.0000, +1.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_bm25_mrr`: mean diff `+0.5000`, 95% CI `[+0.0000, +1.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_recall5`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_mrr`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)

## Conversation Evaluation

- Status: `not_run` — No conversation_cases.jsonl in dataset.

## Tenant Isolation Evaluation

- Status: `not_run` — No tenant_isolation_cases.jsonl in dataset.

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

- Synthetic evaluation sets are suitable for pipeline verification and regression checks, not external real-world accuracy claims.
- Retrieval latency reflects a small local corpus in SQLite + NumPy exact search, not multi-tenant production scale.
- Unless generation evaluation reports `status=completed` with a live model, end-to-end answer faithfulness and citation behavior remain unmeasured.
- Human calibration against blind dual-annotator claim entailment labels remains `not_run`.
