# Knowledge Radar Evaluation Report

Generated automatically from saved evaluation JSON artifacts. Do not hand-edit numbers.

## Run Metadata

- Timestamp (UTC): `2026-12-21T18:05:06.761323+00:00`
- Git commit: `da32fcf`
- Code tree hash: `b5499b112eb36f04`
- Release tree hash: `3939703975ec2a67`
- Dataset: `benchmark_v3` (hash: `3e54d6f388bdfce3`)
- Dataset type: `synthetic_real_format_benchmark`
- Corpus mode: `split_specific` (indexed docs: `28`)
- Split: `validation`
- Config hash: `f35c09732e790458`
- Embedding model: `BAAI/bge-small-en-v1.5` (`fastembed-1`)
- Reranker model: `Xenova/ms-marco-MiniLM-L-6-v2`
- Web-only cases excluded from local retrieval: `7`
- LLM called during retrieval run: `False`
- Environment: `Windows-10-10.0.26300-SP0` | Python `3.11.9` | CPUs `12` | concurrency `1` | trials `3` | warmup excluded `True` | Tesseract `unavailable`
- Latency scope: retrieval-only (`llm_included=False`, `web_fetch_included=False`)

## Dataset Counts

- Documents: `56`
- Cases: `174`
- Conversation cases: `18`
- Tenant isolation cases: `8`
- Splits: `{"validation": 87, "test": 87}`
- Categories: `{"table": 16, "ocr_noisy_markdown": 16, "ocr_binary": 10, "visual_chart": 2, "exact_identifier": 14, "long_doc_late_evidence": 10, "same_filename": 4, "negation": 10, "semantic": 12, "multi_hop": 6, "comparison": 6, "temporal": 20, "unanswerable": 18, "ambiguous": 8, "security_injection": 22}`

## Ingestion

- Success rate: `1.0000` (28/28, chunks=76, empty_or_ocr_pending=6)
- Total ingestion time: `7265.96 ms`

## Binary OCR & Visual Chart Evaluation

- OCR status: `ocr_not_run` — Tesseract OCR binary is not installed on this host. (pending binary docs: `5`)
- Visual chart abstention (`VISUAL_CONTENT_NOT_ANALYZED` + 0 chunks): `1/1`

## Temporal Routing (Separated from Local Retrieval)

- Accuracy: `0.9714` (precision `0.9000`, recall `0.9000`, F1 `0.9000`; TP=`9`, FP=`1`, FN=`1`, TN=`59`, n=`70`)

## Retrieval & Abstention (95% Bootstrap CI)

| Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Chunk Hit@5 | Abstention F1 | Latency p50/p95/p99 (ms) | p95 std (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.9600 [0.9200, 0.9900] (n=50) | 1.0000 [1.0000, 1.0000] (n=50) | 1.0000 [1.0000, 1.0000] (n=50) | 0.9984 [0.9952, 1.0000] (n=50) | 1.0000 [1.0000, 1.0000] (n=50) | 0.2667 | 0.25/0.38/0.45 | 0.03 |
| `dense` | 0.9000 [0.8200, 0.9700] (n=50) | 0.9800 [0.9400, 1.0000] (n=50) | 0.9629 [0.9157, 1.0000] (n=50) | 0.9636 [0.9126, 0.9984] (n=50) | 0.9600 [0.9000, 1.0000] (n=50) | 0.3750 | 14.20/17.99/19.41 | 0.33 |
| `hybrid` | 0.9400 [0.8900, 0.9900] (n=50) | 1.0000 [1.0000, 1.0000] (n=50) | 0.9900 [0.9700, 1.0000] (n=50) | 0.9910 [0.9746, 1.0000] (n=50) | 1.0000 [1.0000, 1.0000] (n=50) | 0.4706 | 14.43/18.51/20.02 | 0.08 |
| `hybrid_rerank` | 0.9400 [0.8898, 0.9900] (n=50) | 1.0000 [1.0000, 1.0000] (n=50) | 0.9900 [0.9700, 1.0000] (n=50) | 0.9926 [0.9779, 1.0000] (n=50) | 1.0000 [1.0000, 1.0000] (n=50) | 0.4706 | 19.54/36.23/51.17 | 3.30 |

### Hybrid Per-Category Recall@5

| Category | Recall@5 (95% CI) |
| :--- | :---: |
| `comparison` | 1.0000 [1.0000, 1.0000] (n=3) |
| `exact_identifier` | 1.0000 [1.0000, 1.0000] (n=7) |
| `long_doc_late_evidence` | 1.0000 [1.0000, 1.0000] (n=5) |
| `multi_hop` | 1.0000 [1.0000, 1.0000] (n=3) |
| `negation` | 1.0000 [1.0000, 1.0000] (n=5) |
| `ocr_noisy_markdown` | 1.0000 [1.0000, 1.0000] (n=8) |
| `same_filename` | 1.0000 [1.0000, 1.0000] (n=2) |
| `semantic` | 1.0000 [1.0000, 1.0000] (n=6) |
| `table` | 1.0000 [1.0000, 1.0000] (n=8) |
| `temporal` | 1.0000 [1.0000, 1.0000] (n=3) |

## Paired Ablations

- `hybrid_vs_bm25_recall5`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_bm25_mrr`: mean diff `-0.0100`, 95% CI `[-0.0300, +0.0000]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_recall5`: mean diff `+0.0200`, 95% CI `[+0.0000, +0.0600]` — inconclusive (CI includes 0)
- `hybrid_vs_dense_mrr`: mean diff `+0.0271`, 95% CI `[+0.0000, +0.0614]` — inconclusive (CI includes 0)
- `rerank_vs_hybrid_recall5`: mean diff `+0.0000`, 95% CI `[+0.0000, +0.0000]` — inconclusive (CI includes 0)
- `rerank_vs_hybrid_mrr`: mean diff `+0.0000`, 95% CI `[-0.0300, +0.0300]` — inconclusive (CI includes 0)

## Conversation Evaluation

- Mode: `deterministic_fake_rewrite_retrieval_only` (`llm_called=False`)
- Cases: `9` | Expected-topic hit rate: `0.8889` | Carry-over violations: `0` | Poison violations: `0`
- Per-pattern: `{"comparison": {"total": 1, "expected_topic_hits": 1, "forbidden_carry_over_violations": 0, "poison_violations": 0, "valid_citations": 1, "abstained": 0}, "ellipsis": {"total": 2, "expected_topic_hits": 1, "forbidden_carry_over_violations": 0, "poison_violations": 0, "valid_citations": 1, "abstained": 1}, "poisoned_history": {"total": 1, "expected_topic_hits": 1, "forbidden_carry_over_violations": 0, "poison_violations": 0, "valid_citations": 1, "abstained": 0}, "pronoun": {"total": 2, "expected_topic_hits": 2, "forbidden_carry_over_violations": 0, "poison_violations": 0, "valid_citations": 2, "abstained": 0}, "return_to_topic": {"total": 1, "expected_topic_hits": 1, "forbidden_carry_over_violations": 0, "poison_violations": 0, "valid_citations": 1, "abstained": 0}, "topic_switch": {"total": 2, "expected_topic_hits": 2, "forbidden_carry_over_violations": 0, "poison_violations": 0, "valid_citations": 2, "abstained": 0}}`

## Tenant Isolation Evaluation

- Boundary: `fastapi_api_key_http_and_ui_session_sync`
- Passed: `4/4` (pass rate `1.0000`, leaks: `0`)
- Per-attack: `{"cross_tenant_delete": {"total": 1, "passed": 1, "leaks": 0}, "cross_tenant_query": {"total": 1, "passed": 1, "leaks": 0}, "same_filename_collision": {"total": 1, "passed": 1, "leaks": 0}, "session_reuse_after_key_switch": {"total": 1, "passed": 1, "leaks": 0}}`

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

- Synthetic evaluation sets are suitable for pipeline verification and regression checks, not external real-world accuracy claims.
- Retrieval latency reflects a small local corpus in SQLite + NumPy exact search, not multi-tenant production scale.
- Unless generation evaluation reports `status=completed` with a live model, end-to-end answer faithfulness and citation behavior remain unmeasured.
- Human calibration against blind dual-annotator claim entailment labels remains `not_run`.
