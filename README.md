# Knowledge Radar (`2.0.0-rc1`)

Tenant-isolated, provenance-preserving document-intelligence and RAG application built with Python 3.11+, FastAPI, SQLite (WAL), NumPy, FastEmbed, and Streamlit.

> **Release status: `2.0.0-rc1` (release candidate, not yet production-certified).** Live LLM generation evaluation remains `not_run` in this environment because no provider API credentials or local Ollama server were available, and blind human claim-entailment calibration remains `not_run` (`0/105` human labels).

## What It Does vs. What It Does Not Do

**Implemented:**
- Ingestion for PDFs (PyMuPDF layout-aware blocks, tables, block bboxes, HTTP link targets, optional Tesseract OCR merged with native content and bounded timeouts), images (Pillow local pixel checks without mutating global limits, multi-frame warning, optional Tesseract OCR), static HTML webpages (SSRF-safe IP-pinned HTTP client, same-site canonical validation, separate `published_at`/`modified_at` dates, DOM deduplication), YouTube captions (strict hostname parsing, segment/char/time caps, start/end timestamps, auto-generated caption warnings), and strict UTF-8 TXT/Markdown.
- Document identity that never overwrites different files sharing a filename: new uploads create distinct logical documents; updating an existing document requires explicit `document_id`. Exact duplicate content deduplicates by `tenant_id + SHA-256(content) + parser_version`.
- Structure-aware, token-bounded chunking (target 550 tokens, max 700, overlap 80) wired to the configured embedding model's tokenizer (`APPROXIMATE_TOKENIZER` warning emitted if absent), repeating table headers, carrying bboxes/link targets, and marking `offset_quality=approximate` on overlaps/hard splits.
- Persistent **SQLite (WAL mode)** storage as the single system of record, storing `float32` BLOB embeddings with model/version/dimension checks, optional SHA-256 cached model checksum verification (`KR_EMBEDDING_CHECKSUMS_JSON`), exact NumPy cosine search, and inverted-index Okapi BM25 combined via Reciprocal Rank Fusion (`k=60`). ChromaDB is intentionally **not** used.
- Optional real cross-encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2` via FastEmbed), **disabled by default** because validation ablations on both `benchmark_v2` and `benchmark_v3` showed inconclusive MRR gains.
- Verification policies (`KR_VERIFICATION_POLICY=warn|revise|abstain`), bounded single-pass revision with summed per-stage token accounting (`temporal_classifier`, `generation`, `revision`, `verification`), and upfront per-tenant concurrency/token budget reservation computed from configured bounds (`Settings.computed_tokens_reserve_per_query()`, single-process scope).
- Chunk-level web provenance (`fetched_url`, `claimed_canonical_url`, `web_content_hash`, section path, character offsets, `published_at`/`modified_at`/`fetched_at`, heuristic authority, `token_count_approximate`).
- Versioned FastAPI REST API (`/api/v1`) with bounded background ingestion jobs, cancellation, version listing, async thread offloading, tenant-scoped auth/isolation, local-mode drive-by/Origin/custom-header protection, explicit CORS, trusted hosts, CSP, per-tenant concurrency/token/rate limits, and fixed server-side LLM provider allowlist (`gemini`, `openrouter`, `nvidia`, `ollama`, admin-only IP-pinned HTTPS `custom`).
- Production-path evaluation suite (`evaluation/`, `scripts/run_evaluation.py`) with `split_specific` corpus enforcement (`documents_manifest.json`), separated temporal routing vs local retrieval, separate binary OCR / OCR-noisy Markdown / visual-chart checks, conversation runner (`conversation_runner.py`), tenant-isolation HTTP runner (`isolation_runner.py`), blind 105-pair calibration packet, `code_tree_hash`, `release_tree_hash`, and structured Markdown table verification (`python -m evaluation.report --check-readme`).

**Not Implemented (No Fake Fallbacks):**
- Image ingestion is **OCR-only**; there is no vision model or chart/diagram visual interpretation.
- No audio transcription (Whisper); YouTube ingestion requires captions.
- No JavaScript execution when fetching webpages.
- No claim-entailment score when `KR_VERIFICATION_MODE=none`; unverified answers report `not_verified`.
- No distributed vector database (Qdrant/pgvector) or external job broker (Celery/Redis); see measured scale ceiling and backup/restore notes in [`docs/operations.md`](docs/operations.md).

## Architecture

See [`docs/architecture.md`](docs/architecture.md), [`docs/security.md`](docs/security.md), [`docs/evaluation.md`](docs/evaluation.md), [`docs/operations.md`](docs/operations.md), and [`docs/limitations.md`](docs/limitations.md).

## Quick Start (Local)

```powershell
uv sync --frozen --extra ui --extra dev
copy .env.example .env
uv run uvicorn knowledge_radar.api.app:create_app --factory --host 127.0.0.1 --port 8000
uv run streamlit run src/knowledge_radar/ui/streamlit_app.py --server.address 127.0.0.1
```

## Quick Start (Docker)

```powershell
docker build -t knowledge-radar:2.0.0-rc1 .
docker run --rm -p 8000:8000 `
  -e 'KR_API_KEYS_JSON=[{"key":"replace-with-a-strong-random-32-char-key","principal_id":"alice","tenant_id":"tenant_a","display_name":"Alice"}]' `
  -e KR_TRUSTED_HOSTS='["localhost","127.0.0.1"]' `
  knowledge-radar:2.0.0-rc1
```

## Evaluation Summary (Generated Artifacts Only)

All numbers below come directly from saved artifacts generated at commit `da32fcf` (`code_tree_hash` `b5499b112eb36f04`, `release_tree_hash` `3939703975ec2a67`, `config_hash` `f35c09732e790458`, embedding model `BAAI/bge-small-en-v1.5`, `fastembed-1`, Windows-10 / Python 3.11.9 / 12 CPUs, concurrency `1`, `3` latency trials after warmup, retrieval-only latency excluding LLM/web fetch):

- `smoke_v1` (`shared_corpus`, hash `7fa456e4718b0e42`, 4 docs / 6 cases / 4 chunks): `hybrid` Recall@5 `1.0000`, MRR `1.0000`, Abstention F1 `1.0000` ([`latest_smoke_report.md`](evaluation/results/latest_smoke_report.md)).
- `benchmark_v2` v2.1.0 (`shared_corpus`, hash `eab4d6196f431624`, **76 docs / 156 cases / 104 chunks**, split 79 val / 77 test).
- `benchmark_v3` v3.2.0 (`split_specific` — **28 docs / 76 chunks per split** via `documents_manifest.json`, hash `3e54d6f388bdfce3`, **56 docs / 174 cases / 18 conversation / 8 tenant-isolation**, split 87 val / 87 test; `7` val and `6` test web-only temporal queries excluded from local retrieval).

| Dataset & Split | Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Abstention F1 | Latency p50/p95/p99 (ms) | p95 std (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `benchmark_v2` val (`n=66` ans, `10` unans) | `hybrid` | 0.8864 | 1.0000 | 0.9659 | 0.9746 | 0.4615 | 15.77 / 20.55 / 22.03 | 0.21 |
| `benchmark_v2` val (`n=66` ans, `10` unans) | `hybrid_rerank` | 0.9091 | 1.0000 | 0.9773 | 0.9842 | 0.4615 | 19.68 / 32.55 / 36.56 | 1.40 |
| `benchmark_v2` test (`n=65` ans, `9` unans) | `hybrid` | 0.8846 | 1.0000 | 0.9769 | 0.9805 | 0.5000 | 15.98 / 20.16 / 23.53 | 0.75 |
| `benchmark_v3` val (`n=50` ans, `13` unans) | `hybrid` | 0.9400 | 1.0000 | 0.9900 | 0.9910 | 0.4706 | 14.43 / 18.51 / 20.02 | 0.08 |
| `benchmark_v3` val (`n=50` ans, `13` unans) | `hybrid_rerank` | 0.9400 | 1.0000 | 0.9900 | 0.9926 | 0.4706 | 19.54 / 36.23 / 51.17 | 3.30 |
| `benchmark_v3` test (`n=51` ans, `13` unans) | `hybrid` | 0.8922 | 0.9608 | 0.9412 | 0.9439 | 0.4211 | 15.43 / 24.18 / 27.03 | 1.96 |

**Executed subsystem checks (`benchmark_v3`, commit `da32fcf`):**
- **Conversation runner (`deterministic_fake_rewrite_retrieval_only`, `llm_called=False`):** val expected-topic hit `0.8889` (`8/9`, `0` carry-over violations, `0` poison violations); test expected-topic hit `1.0000` (`9/9`, `0` carry-over violations, `0` poison violations).
- **Tenant isolation runner (`fastapi_api_key_http_and_ui_session_sync`):** val `4/4` (`0` leaks); test `4/4` (`0` leaks).
- **Visual chart abstention (`VISUAL_CONTENT_NOT_ANALYZED` + 0 chunks):** val `1/1`, test `1/1`.
- **Binary OCR (Windows local):** `ocr_not_run` (Tesseract absent; `5` pending binary docs per split). Real Tesseract OCR runs in Linux GitHub Actions CI (`release-evidence` artifact).
- **Web verification fixtures (`mocked_search_and_http_boundary_no_oracle_ids`):** `benchmark_v3` temporal accuracy `1.0000`, conflict F1 `0.8889` (precision `1.0000`, recall `0.8000`), date coverage `0.5556`, authoritative rate `0.4444`.
- **Temporal routing (`benchmark_v3`, separated from local retrieval):** val accuracy `0.9714` (`TP=9, FP=1, FN=1, TN=59, n=70`), test accuracy `1.0000` (`TP=10, FP=0, FN=0, TN=60, n=70`); legacy `benchmark_v2` reports `not_applicable`.
- **Generation quality:** `not_run` (no LLM API keys or Ollama instance available).
- **Blind human claim-entailment calibration:** `not_run` (`0/105` human-labelled rows; generator manifest escrowed outside repo with SHA-256 commitment in [`evaluation/calibration/commitment.json`](evaluation/calibration/commitment.json)). See [`docs/evaluation.md`](docs/evaluation.md).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
