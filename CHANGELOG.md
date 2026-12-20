# Changelog

## 2.0.0 — Full Architecture, Security, Retrieval & Evaluation Overhaul

### Breaking Changes
- Migrated codebase to `src/knowledge_radar/` with `pyproject.toml` and `uv.lock`; removed `requirements.txt`.
- Replaced duplicated root `app.py`, `deployments/fastapi_app/`, `deployments/streamlit_app/`, `templates/index.html`, `modules/`, `extractors/`, and `example_extraction.py` with one FastAPI factory (`knowledge_radar.api.app:create_app`, `/api/v1`) and one thin Streamlit UI (`src/knowledge_radar/ui/streamlit_app.py`).
- Removed `cloud_base_url` and client-supplied `tenant_id` from public request schemas.
- Enabled loopback-only restriction for `KR_AUTH_MODE=local` and mandatory API keys (`KR_AUTH_MODE=api_key`) for non-local deployments.

### Major Fixes
- Replaced CRC32 hash vectors with real local ONNX embeddings (`BAAI/bge-small-en-v1.5` via FastEmbed), inverted-index Okapi BM25, Reciprocal Rank Fusion (`k=60`), optional real cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`, off by default), diversity caps, near-duplicate filtering, and calibrated abstention thresholds.
- Replaced in-memory lists and unused ChromaDB with persistent SQLite (WAL mode) storing documents, versions, chunks, float32 BLOB embeddings, sessions, turns, jobs, and evaluation run metadata with strict tenant scoping.
- Replaced string-sentinel errors, filename+size deduplication, and blind text flattening with typed exceptions, `tenant_id + SHA-256 + parser_version` dedup/versioning, structure-aware token-bounded chunking with repeated table headers, and end-to-end provenance mapped to `[E#]` citations.
- Replaced token-overlap faithfulness, fake citation validity, and word-count token totals with deterministic citation validation, optional entailment claim verification (`not_verified` when unconfigured), real provider token usage (or `null`), and `finish_reason` truncation reporting.
- Hardened SSRF (IP-pinned HTTP client with TLS SNI verification and manual redirect checks), CORS, trusted hosts, CSRF checks, rate limiting, streaming upload limits, magic-byte sniffing, PDF/image DoS bounds, prompt-injection delimiters, secret redaction, and UI XSS sanitization.

### Removed Invalid Code & Claims
- Removed evaluation-only retrieval/reranker/web-snapshot adapters, extractive sentence-copy generation scripts (`exp05`/`exp06a`), hardcoded conflict rules, invalid plots/CSVs, stale docs, hardcoded `41/41` and `97.86% Recall@5` / `95.87% Faithfulness` badges, and `chromadb`/`openai`/`pypdf`/`pdfplumber` dependencies.
