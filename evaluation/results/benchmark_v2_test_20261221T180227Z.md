# Knowledge Radar Evaluation Report

Generated automatically from saved evaluation JSON artifacts. Do not hand-edit numbers.

## Run Metadata

- Timestamp (UTC): `2026-12-21T18:02:27.347073+00:00`
- Git commit: `da32fcf`
- Code tree hash: `b5499b112eb36f04`
- Release tree hash: `3939703975ec2a67`
- Dataset: `benchmark_v2` (hash: `eab4d6196f431624`)
- Dataset type: `synthetic_engineering_benchmark`
- Corpus mode: `shared_corpus` (indexed docs: `76`)
- Split: `test`
- Config hash: `f35c09732e790458`
- Embedding model: `BAAI/bge-small-en-v1.5` (`fastembed-1`)
- Reranker model: `disabled`
- Web-only cases excluded from local retrieval: `0`
- LLM called during retrieval run: `False`
- Environment: `Windows-10-10.0.26300-SP0` | Python `3.11.9` | CPUs `12` | concurrency `1` | trials `3` | warmup excluded `True` | Tesseract `unavailable`
- Latency scope: retrieval-only (`llm_included=False`, `web_fetch_included=False`)

## Dataset Counts

- Documents: `76`
- Cases: `156`
- Conversation cases: `0`
- Tenant isolation cases: `0`
- Splits: `{"test": 77, "validation": 79}`
- Categories: `{"keyword-heavy": 20, "entity-specific": 15, "factual": 20, "semantic": 20, "multi-hop": 15, "comparison": 15, "temporal": 15, "table": 3, "ocr_degraded": 3, "security_injection": 6, "ambiguous": 6, "unanswerable": 13, "exact_identifier": 3, "long_doc_late_evidence": 2}`

## Ingestion

- Success rate: `1.0000` (76/76, chunks=104, empty_or_ocr_pending=0)
- Total ingestion time: `7100.66 ms`

## Binary OCR & Visual Chart Evaluation

- OCR status: `not_applicable` — not executed (pending binary docs: `0`)

## Temporal Routing (Separated from Local Retrieval)

- Status: `not_applicable` — Dataset lacks explicit requires_web/expected_temporal_intent schema.

## Retrieval & Abstention (95% Bootstrap CI)

| Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Chunk Hit@5 | Abstention F1 | Latency p50/p95/p99 (ms) | p95 std (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.8846 [0.8154, 0.9385] (n=65) | 1.0000 [1.0000, 1.0000] (n=65) | 0.9769 [0.9462, 1.0000] (n=65) | 0.9794 [0.9580, 0.9954] (n=65) | 1.0000 [1.0000, 1.0000] (n=65) | 0.5000 | 0.35/0.54/0.60 | 0.04 |
| `dense` | 0.8692 [0.7998, 0.9308] (n=65) | 1.0000 [1.0000, 1.0000] (n=65) | 0.9536 [0.9059, 0.9897] (n=65) | 0.9610 [0.9250, 0.9893] (n=65) | 1.0000 [1.0000, 1.0000] (n=65) | 0.3636 | 15.76/19.24/21.33 | 0.13 |
| `hybrid` | 0.8846 [0.8154, 0.9385] (n=65) | 1.0000 [1.0000, 1.0000] (n=65) | 0.9769 [0.9462, 1.0000] (n=65) | 0.9805 [0.9590, 0.9975] (n=65) | 1.0000 [1.0000, 1.0000] (n=65) | 0.5000 | 15.98/20.16/23.53 | 0.75 |

### Hybrid Per-Category Recall@5

| Category | Recall@5 (95% CI) |
| :--- | :---: |
| `comparison` | 1.0000 [1.0000, 1.0000] (n=8) |
| `entity-specific` | 1.0000 [1.0000, 1.0000] (n=7) |
| `exact_identifier` | 1.0000 [1.0000, 1.0000] (n=2) |
| `factual` | 1.0000 [1.0000, 1.0000] (n=12) |
| `keyword-heavy` | 1.0000 [1.0000, 1.0000] (n=10) |
| `long_doc_late_evidence` | 1.0000 [1.0000, 1.0000] (n=1) |
| `multi-hop` | 1.0000 [1.0000, 1.0000] (n=8) |
| `ocr_degraded` | 1.0000 [1.0000, 1.0000] (n=1) |
| `semantic` | 1.0000 [1.0000, 1.0000] (n=11) |
| `table` | 1.0000 [1.0000, 1.0000] (n=1) |
| `temporal` | 1.0000 [1.0000, 1.0000] (n=4) |

## Paired Ablations

- `hybrid_vs_bm25_recall5`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_bm25_mrr`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_recall5`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_mrr`: mean diff `+0.0233`, 95% CI `[-0.0103, +0.0621]` — inconclusive (CI includes 0)

## Conversation Evaluation

- Status: `not_run` — No conversation_cases.jsonl in dataset.

## Tenant Isolation Evaluation

- Status: `not_run` — No tenant_isolation_cases.jsonl in dataset.

## Web Verification

- Fixture mode: `mocked_search_and_http_boundary_no_oracle_ids`
- Temporal intent accuracy: `1.0000` (F1 `1.0000`)
- Conflict detection precision/recall/F1: `1.0000` / `1.0000` / `1.0000`
- Source date coverage: `0.9091`
- Authoritative source rate: `0.3636`

## Generation Quality

- Status: `not_run` — Skipped (pass --run-generation with valid LLM API credentials or Ollama).
- No extractive sentence-copy baseline is reported as LLM quality.

## Limitations

- Synthetic evaluation sets are suitable for pipeline verification and regression checks, not external real-world accuracy claims.
- Retrieval latency reflects a small local corpus in SQLite + NumPy exact search, not multi-tenant production scale.
- Unless generation evaluation reports `status=completed` with a live model, end-to-end answer faithfulness and citation behavior remain unmeasured.
- Human calibration against blind dual-annotator claim entailment labels remains `not_run`.
