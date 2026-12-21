# Knowledge Radar (`2.0.0-rc1`)

Tenant-isolated, provenance-preserving document-intelligence and RAG application built with Python 3.11+, FastAPI, SQLite (WAL), NumPy, FastEmbed, and Streamlit.

> **Release status: `v2.0.0-rc1` (release candidate, not yet production-certified).** Live LLM generation evaluation remains `not_run` in this environment because no provider API credentials or local Ollama server were available, and claim-entailment verification is not yet calibrated against human-labelled samples.

## What It Does vs. What It Does Not Do

**Implemented:**
- Ingestion for PDFs (PyMuPDF layout-aware blocks, tables, block bboxes, HTTP link targets, optional Tesseract OCR merged with native content and bounded timeouts), images (Pillow local pixel checks without mutating global limits, multi-frame warning, optional Tesseract OCR), static HTML webpages (SSRF-safe IP-pinned HTTP client, same-site canonical validation, separate `published_at`/`modified_at` dates, DOM deduplication), YouTube captions (strict hostname parsing, segment/char/time caps, start/end timestamps, auto-generated caption warnings), and strict UTF-8 TXT/Markdown.
- Document identity that never overwrites different files sharing a filename: new uploads create distinct logical documents; updating an existing document requires explicit `document_id` (UI radio or form field). Exact duplicate content deduplicates by `tenant_id + SHA-256(content) + parser_version`.
- Structure-aware, token-bounded chunking (target 550 tokens, max 700, overlap 80) wired to the configured embedding model's tokenizer (`APPROXIMATE_TOKENIZER` warning emitted if absent), repeating table headers, carrying bboxes/link targets, and marking `offset_quality=approximate` on overlaps/hard splits.
- Persistent **SQLite (WAL mode)** storage as the single system of record, storing `float32` BLOB embeddings with model/version/dimension checks, exact NumPy cosine search, and inverted-index Okapi BM25 combined via Reciprocal Rank Fusion (`k=60`). ChromaDB is intentionally **not** used.
- Optional real cross-encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2` via FastEmbed), **disabled by default** because validation ablation showed inconclusive MRR gain.
- Versioned FastAPI REST API (`/api/v1`) with bounded background ingestion jobs, cancellation, version listing, async thread offloading, tenant-scoped auth/isolation, local-mode drive-by/Origin/custom-header protection, explicit CORS, trusted hosts, CSP, per-tenant concurrency/token/rate limits, and fixed server-side LLM provider allowlist (`gemini`, `openrouter`, `nvidia`, `ollama`, admin-only IP-pinned HTTPS `custom`).
- Security defaults fail closed: `KR_ALLOW_BYOK=false`, `KR_ALLOW_ARBITRARY_MODELS=false`, `KR_ALLOW_LOCAL_CUSTOM_PROVIDER=false`, `KR_ALLOW_NONSTANDARD_WEB_PORTS=false`, `KR_ENABLE_TEMPORAL_LLM_CLASSIFIER=false`.
- Thin Streamlit UI backed by the shared service layer with loopback bind guardrail, principal-switch state clearing, bounded uploads, background job polling/cancellation, document-version inspection, and XSS-safe markdown/image/URL sanitization.
- Production-path evaluation suite (`evaluation/`, `scripts/run_evaluation.py`) with platform-stable LF-normalized dataset hashing, README consistency check (`python -m evaluation.report --check-readme`), and `EvaluationRunRepository` persistence (`--record-db`).

**Not Implemented (No Fake Fallbacks):**
- Image ingestion is **OCR-only**; there is no vision model or chart/diagram visual interpretation.
- No audio transcription (Whisper); YouTube ingestion requires captions.
- No JavaScript execution when fetching webpages.
- No claim-entailment score when `KR_VERIFICATION_MODE=none`; unverified answers report `not_verified`.
- No distributed vector database (Qdrant/pgvector) or external job broker (Celery/Redis); see scale limits and migration triggers in [`docs/limitations.md`](docs/limitations.md).

## Architecture

```text
src/knowledge_radar/
├── config.py          # Typed settings, provider & model allowlists, fail-closed invariants
├── auth.py            # Loopback-local or SHA-256 API-key principal resolution
├── container.py       # Shared dependency wiring (API, UI, evaluation)
├── domain/            # Pydantic models & enums
├── storage/           # SQLite WAL migrations & tenant-scoped repositories
├── ingestion/         # PDF, OCR-only image, webpage, YouTube, tokenizer chunker, bounded jobs
├── retrieval/         # FastEmbed dense, inverted-index BM25, Hybrid RRF, optional cross-encoder
├── generation/        # Fixed async LLM clients (IP-pinned custom), router, strict XML prompts, citations, verification
├── web/               # IP-pinned SSRF-safe HTTP (deadlines, port policy, decompression caps), search sanitizer, temporal & claim checks
├── services/          # IndexingService, SessionService (structured entity rewrite), QueryService
├── api/               # Thin FastAPI factory (/health, /ready, /api/v1/*)
└── ui/                # Thin Streamlit client + markdown/image/URL sanitizer
```

See [`docs/architecture.md`](docs/architecture.md), [`docs/security.md`](docs/security.md), [`docs/evaluation.md`](docs/evaluation.md), and [`docs/limitations.md`](docs/limitations.md).

## Quick Start (Local)

```powershell
# 1. Install locked dependencies (Python 3.11+)
uv sync --frozen --extra ui --extra dev
copy .env.example .env

# 2. Run the FastAPI server (loopback-only local mode; mutations require X-KR-Local-Request: 1)
uv run uvicorn knowledge_radar.api.app:create_app --factory --host 127.0.0.1 --port 8000

# 3. Run the Streamlit UI (in a second terminal)
uv run streamlit run src/knowledge_radar/ui/streamlit_app.py --server.address 127.0.0.1
```

For OCR on scanned PDFs/images, install the `tesseract-ocr` system binary (bundled in the Docker image).

## Quick Start (Docker)

The image installs strictly from `uv.lock`, defaults to `KR_ENV=production`, `KR_AUTH_MODE=api_key`, and `KR_ALLOW_BYOK=false`, runs as non-root `appuser`, and fails closed if `KR_API_KEYS_JSON` is omitted.

```powershell
docker build -t knowledge-radar:2.0.0-rc1 .
docker run --rm -p 8000:8000 `
  -e 'KR_API_KEYS_JSON=[{"key":"replace-with-a-strong-random-32-char-key","principal_id":"alice","tenant_id":"tenant_a","display_name":"Alice"}]' `
  -e KR_TRUSTED_HOSTS='["localhost","127.0.0.1"]' `
  knowledge-radar:2.0.0-rc1
```

## Tests & Quality Gates

```powershell
uv run ruff check src tests evaluation scripts --ignore E501
uv run ruff format --check src tests evaluation scripts
uv run mypy src/knowledge_radar
uv run pytest -m "not slow" --cov=knowledge_radar --cov-fail-under=70
uv run pytest -m slow
uv run python -m evaluation.report --check-readme
uv run pip-audit
```

## Evaluation Summary (Generated Artifacts Only)

All numbers below come directly from saved artifacts generated at commit `dd30c7e` (config hash `67d47362924e6c73`, embedding model `BAAI/bge-small-en-v1.5`, `fastembed-1`, Windows-10 / Python 3.11.9 / 12 CPUs, warm model state, retrieval-only latency excluding LLM/web fetch):

- `smoke_v1` (synthetic smoke only, hash `7fa456e4718b0e42`, 4 docs / 6 cases): `hybrid` Recall@5 `1.0000`, MRR `1.0000`, Abstention F1 `1.0000` ([`latest_smoke_report.md`](evaluation/results/latest_smoke_report.md)).
- `benchmark_v2` v2.1.0 (synthetic engineering benchmark, LF-normalized hash `eab4d6196f431624`, **76 docs / 156 cases / 104 chunks**, split 79 validation / 77 test):

| Split | Strategy | Recall@1 (95% CI) | Recall@5 (95% CI) | MRR (95% CI) | nDCG@5 (95% CI) | Abstention F1 | Latency p50/p95/p99 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation (`n=66` ans, `10` unans) | `hybrid` | 0.8864 [0.8182, 0.9470] | 1.0000 [1.0000, 1.0000] | 0.9659 [0.9280, 0.9924] | 0.9746 [0.9466, 0.9944] | 0.4615 | 16.41 / 20.68 / 25.04 |
| Validation (`n=66` ans, `10` unans) | `hybrid_rerank` | 0.9091 [0.8409, 0.9621] | 1.0000 [1.0000, 1.0000] | 0.9773 [0.9470, 1.0000] | 0.9842 [0.9637, 1.0000] | 0.4615 | 21.46 / 40.05 / 71.08 |
| Locked Test (`n=65` ans, `9` unans) | `hybrid` | 0.8846 [0.8154, 0.9385] | 1.0000 [1.0000, 1.0000] | 0.9769 [0.9462, 1.0000] | 0.9805 [0.9590, 0.9975] | 0.5000 | 18.28 / 25.01 / 26.46 |

**Important limitations:**
- `benchmark_v2` is a synthetic corpus; paired ablations (`hybrid` vs `bm25`, `hybrid` vs `dense`, `hybrid_rerank` vs `hybrid`) all have 95% bootstrap CIs overlapping zero.
- Retrieval-only gating catches off-domain queries without sacrificing answerable recall (66/66 validation answerables retained), while topically adjacent unanswerables still require generation-stage abstention and calibrated entailment verification (hence validation Abstention F1 `0.4615`, test `0.5000`).
- **Web verification fixtures** (`mocked_search_and_http_boundary_no_oracle_ids`): temporal intent accuracy `1.0000` (13 cases), conflict detection F1 `1.0000` (7 cases), source date coverage `0.9091`, authoritative source rate `0.3636`.
- **Generation quality evaluation:** `not_run` (no LLM API keys or Ollama instance were available in this environment). See [`docs/evaluation.md`](docs/evaluation.md) to reproduce with live credentials.

## API Endpoints

- `GET /health`, `GET /ready`
- `POST /api/v1/documents` (optional `document_id` form field to explicitly version an existing document)
- `GET /api/v1/documents`, `GET /api/v1/documents/{document_id}`, `GET /api/v1/documents/{document_id}/versions`, `DELETE /api/v1/documents/{document_id}`
- `GET /api/v1/jobs/{job_id}`, `DELETE /api/v1/jobs/{job_id}` (cancellation)
- `POST /api/v1/query`
- `GET /api/v1/sessions/{session_id}`, `DELETE /api/v1/sessions/{session_id}`
- `GET /api/v1/providers`
- `POST /api/v1/reindex`

## License

Apache License 2.0 — see [LICENSE](LICENSE).
