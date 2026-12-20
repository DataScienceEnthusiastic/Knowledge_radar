# Knowledge Radar

Tenant-isolated, provenance-preserving document-intelligence and RAG application built with Python 3.11+, FastAPI, SQLite (WAL), NumPy, FastEmbed, and Streamlit.

> Knowledge Radar ingests user-owned documents and web sources, preserves provenance, retrieves evidence using real dense embeddings (`BAAI/bge-small-en-v1.5` via FastEmbed) plus inverted-index BM25 hybrid search (RRF), generates answers with verifiable `[E#]` citations, abstains when evidence is insufficient, isolates every user's data by authenticated tenant, and reports only evaluation results produced by the actual production pipeline.

## What It Does vs. What It Does Not Do

**Implemented:**
- Ingestion for PDFs (PyMuPDF layout-aware blocks, tables, optional Tesseract OCR with confidence), images (Pillow pixel limits + optional Tesseract OCR), static HTML webpages (SSRF-safe pinned HTTP client, DOM deduplication, publication dates), YouTube captions (with start/end timestamps and auto-generated caption warnings), and UTF-8 TXT/Markdown.
- Deduplication by `tenant_id + SHA-256(content) + parser_version` and versioning when a logical source changes.
- Structure-aware, token-bounded chunking (target 550 tokens, max 700, overlap 80) repeating table headers and preserving page, section, table/figure, timestamp, and character-offset provenance.
- Persistent SQLite (WAL mode) storage with float32 BLOB embeddings, exact NumPy cosine search, and inverted-index Okapi BM25 combined via Reciprocal Rank Fusion (`k=60`).
- Optional real cross-encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2` via FastEmbed), **disabled by default** because validation ablation showed inconclusive MRR gain.
- Versioned FastAPI REST API (`/api/v1`) with bounded background ingestion jobs, auth/tenant isolation, explicit CORS, trusted hosts, CSP, sliding-window rate limiting, and fixed server-side LLM provider allowlist (`gemini`, `openrouter`, `nvidia`, `ollama`, admin-only HTTPS `custom`).
- Thin Streamlit UI backed by the shared service layer and XSS-safe markdown/URL sanitization.
- Production-path evaluation suite (`evaluation/`, `scripts/run_evaluation.py`).

**Not Implemented (No Fake Fallbacks):**
- No visual chart/diagram understanding unless an explicit `VisionProvider` is wired (otherwise OCR only, with explicit warning).
- No audio transcription (Whisper); YouTube ingestion requires captions.
- No JavaScript execution when fetching webpages.
- No claim-entailment score when `KR_VERIFICATION_MODE=none`; unverified answers report `not_verified`.
- No distributed vector database (Qdrant/pgvector) or Celery/Redis queue; see scale limits in [`docs/limitations.md`](docs/limitations.md).

## Architecture

```text
src/knowledge_radar/
├── config.py          # Typed settings, fixed provider allowlist, security invariants
├── auth.py            # Loopback-local or SHA-256 API-key principal resolution
├── container.py       # Dependency wiring shared by API, UI, and evaluation
├── domain/            # Pydantic models & enums
├── storage/           # SQLite WAL migrations & tenant-scoped repositories
├── ingestion/         # PDF, image OCR, webpage, YouTube, token chunker, bounded job service
├── retrieval/         # FastEmbed dense, inverted-index BM25, Hybrid RRF, optional cross-encoder
├── generation/        # Fixed async HTTP LLM clients, router/circuit breaker, prompts, citations, verification
├── web/               # IP-pinned SSRF-safe HTTP, discovery search, temporal classifier, claim comparison
├── services/          # IndexingService, SessionService (rewrite/topic-change), QueryService
├── api/               # Thin FastAPI factory (/health, /ready, /api/v1/*)
└── ui/                # Thin Streamlit client + markdown/URL sanitizer
```

See [`docs/architecture.md`](docs/architecture.md), [`docs/security.md`](docs/security.md), and [`docs/limitations.md`](docs/limitations.md).

## Quick Start (Local)

```powershell
# 1. Install dependencies (Python 3.11+)
uv sync --extra ui --extra dev
copy .env.example .env

# 2. Run the FastAPI server (local loopback single-user mode)
uv run uvicorn knowledge_radar.api.app:create_app --factory --host 127.0.0.1 --port 8000

# 3. Run the Streamlit UI (in a second terminal)
uv run streamlit run src/knowledge_radar/ui/streamlit_app.py
```

For OCR on scanned PDFs/images, install the `tesseract-ocr` system binary (bundled automatically in the Docker image).

## Quick Start (Docker)

Non-loopback deployments require `KR_AUTH_MODE=api_key` and at least one entry in `KR_API_KEYS_JSON`.

```powershell
docker build -t knowledge-radar:2.0 .
docker run --rm -p 8000:8000 `
  -e KR_AUTH_MODE=api_key `
  -e 'KR_API_KEYS_JSON=[{"key":"replace-with-strong-random-key","principal_id":"alice","tenant_id":"tenant_a","display_name":"Alice"}]' `
  -e KR_TRUSTED_HOSTS='["localhost","127.0.0.1"]' `
  knowledge-radar:2.0
```

## Tests & Quality Gates

```powershell
uv run ruff check src tests evaluation scripts --ignore E501
uv run ruff format --check src tests evaluation scripts
uv run mypy src/knowledge_radar
uv run pytest --cov=knowledge_radar --cov-fail-under=70 -v
uv run pip-audit
```

## Evaluation Summary (From Generated Artifacts Only)

All numbers below are taken directly from [`evaluation/results/latest_validation_report.md`](evaluation/results/latest_validation_report.md) and [`evaluation/results/latest_test_report.md`](evaluation/results/latest_test_report.md) (generated `2026-12-20`, config hash `228ae43a426a6617`, embedding model `BAAI/bge-small-en-v1.5`, dataset `benchmark_v2` hash `497ec067c9fd1547` — **synthetic engineering benchmark, 63 docs / 129 cases**, connected-component split: 66 validation / 63 test):

| Split | Strategy | Recall@1 (95% CI) | Recall@5 (95% CI) | MRR (95% CI) | nDCG@5 (95% CI) | Abstention F1 | Latency p50/p95/p99 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation (`n=62` answerable) | `hybrid` | 0.8790 [0.8065, 0.9435] | 1.0000 [1.0000, 1.0000] | 0.9651 [0.9301, 0.9919] | 0.9741 [0.9482, 0.9940] | 0.5000 | 10.66 / 14.06 / 15.31 |
| Validation (`n=62` answerable) | `hybrid_rerank` | 0.9032 [0.8306, 0.9597] | 1.0000 [1.0000, 1.0000] | 0.9758 [0.9435, 1.0000] | 0.9831 [0.9603, 1.0000] | 0.5000 | 13.81 / 21.92 / 34.50 |
| Locked Test (`n=61` answerable) | `hybrid` | 0.8770 [0.8033, 0.9346] | 1.0000 [1.0000, 1.0000] | 0.9754 [0.9426, 1.0000] | 0.9805 [0.9576, 0.9987] | 1.0000 | 13.13 / 15.85 / 17.98 |

**Important limitations:**
- Paired ablations (`hybrid` vs `bm25`, `hybrid` vs `dense`, `hybrid_rerank` vs `hybrid`) all had 95% bootstrap CIs overlapping zero on this small synthetic dataset; do not overclaim superiority.
- `benchmark_v2` unanswerable sample sizes are very small (3 in validation, 2 in test).
- **Generation quality evaluation:** `not_run` (no LLM API keys or Ollama instance were available in this environment). No extractive copying is reported as LLM output.
- See [`docs/evaluation.md`](docs/evaluation.md) and [`evaluation/README.md`](evaluation/README.md) to reproduce.

## API Endpoints

- `GET /health`, `GET /ready`
- `POST /api/v1/documents`, `GET /api/v1/documents`, `GET /api/v1/documents/{document_id}`, `DELETE /api/v1/documents/{document_id}`
- `GET /api/v1/jobs/{job_id}`
- `POST /api/v1/query`
- `GET /api/v1/sessions/{session_id}`, `DELETE /api/v1/sessions/{session_id}`
- `GET /api/v1/providers`
- `POST /api/v1/reindex`

## License

Apache License 2.0 — see [LICENSE](LICENSE).
