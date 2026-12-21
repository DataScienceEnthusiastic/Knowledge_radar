# Knowledge Radar (`2.0.0-rc1`)

Tenant-isolated, provenance-preserving document-intelligence and RAG application built with Python 3.11+, FastAPI, SQLite (WAL), NumPy, FastEmbed, and Streamlit.

> **Release status: `2.0.0-rc1` (release candidate, not yet production-certified).** Live LLM generation evaluation remains `not_run` in this environment because no provider API credentials or local Ollama server were available, and claim-entailment verification is not yet calibrated against human-labelled samples (`0/14` human labels).

## What It Does vs. What It Does Not Do

**Implemented:**
- Ingestion for PDFs (PyMuPDF layout-aware blocks, tables, block bboxes, HTTP link targets, optional Tesseract OCR merged with native content and bounded timeouts), images (Pillow local pixel checks without mutating global limits, multi-frame warning, optional Tesseract OCR), static HTML webpages (SSRF-safe IP-pinned HTTP client, same-site canonical validation, separate `published_at`/`modified_at` dates, DOM deduplication), YouTube captions (strict hostname parsing, segment/char/time caps, start/end timestamps, auto-generated caption warnings), and strict UTF-8 TXT/Markdown.
- Document identity that never overwrites different files sharing a filename: new uploads create distinct logical documents; updating an existing document requires explicit `document_id`. Exact duplicate content deduplicates by `tenant_id + SHA-256(content) + parser_version`.
- Structure-aware, token-bounded chunking (target 550 tokens, max 700, overlap 80) wired to the configured embedding model's tokenizer (`APPROXIMATE_TOKENIZER` warning emitted if absent), repeating table headers, carrying bboxes/link targets, and marking `offset_quality=approximate` on overlaps/hard splits.
- Persistent **SQLite (WAL mode)** storage as the single system of record, storing `float32` BLOB embeddings with model/version/dimension checks, optional SHA-256 cached model checksum verification (`KR_EMBEDDING_CHECKSUMS_JSON`), exact NumPy cosine search, and inverted-index Okapi BM25 combined via Reciprocal Rank Fusion (`k=60`). ChromaDB is intentionally **not** used.
- Optional real cross-encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2` via FastEmbed), **disabled by default** because validation ablations on both `benchmark_v2` and `benchmark_v3` showed inconclusive MRR gains.
- Verification policies (`KR_VERIFICATION_POLICY=warn|revise|abstain`), bounded single-pass revision with summed per-stage token accounting (`temporal_classifier`, `generation`, `revision`, `verification`), and upfront per-tenant concurrency/token budget reservation (`TenantUsageTracker`, single-process scope).
- Chunk-level web provenance (`fetched_url`, `claimed_canonical_url`, `web_content_hash`, section path, character offsets, `published_at`/`modified_at`/`fetched_at`, heuristic authority, `token_count_approximate`).
- Versioned FastAPI REST API (`/api/v1`) with bounded background ingestion jobs, cancellation, version listing, async thread offloading, tenant-scoped auth/isolation, local-mode drive-by/Origin/custom-header protection, explicit CORS, trusted hosts, CSP, per-tenant concurrency/token/rate limits, and fixed server-side LLM provider allowlist (`gemini`, `openrouter`, `nvidia`, `ollama`, admin-only IP-pinned HTTPS `custom`).
- Security defaults fail closed: `KR_ALLOW_BYOK=false`, `KR_ALLOW_ARBITRARY_MODELS=false`, `KR_ALLOW_LOCAL_CUSTOM_PROVIDER=false`, `KR_ALLOW_NONSTANDARD_WEB_PORTS=false`, `KR_ENABLE_TEMPORAL_LLM_CLASSIFIER=false`.
- Thin Streamlit UI backed by the shared service layer with loopback bind guardrail, principal-switch state clearing, bounded uploads, background job polling/cancellation, document-version inspection, and XSS-safe markdown/image/URL sanitization.
- Production-path evaluation suite (`evaluation/`, `scripts/run_evaluation.py`) with platform-stable LF-normalized dataset hashing, `code_tree_hash`, repeated latency trials with warmup exclusion, README/`docs/evaluation.md` drift checking (`python -m evaluation.report --check-readme`), and `EvaluationRunRepository` persistence (`--record-db`).

**Not Implemented (No Fake Fallbacks):**
- Image ingestion is **OCR-only**; there is no vision model or chart/diagram visual interpretation.
- No audio transcription (Whisper); YouTube ingestion requires captions.
- No JavaScript execution when fetching webpages.
- No claim-entailment score when `KR_VERIFICATION_MODE=none`; unverified answers report `not_verified`.
- No distributed vector database (Qdrant/pgvector) or external job broker (Celery/Redis); see measured scale ceiling and backup/restore notes in [`docs/operations.md`](docs/operations.md).

## Architecture

```text
src/knowledge_radar/
├── config.py          # Typed settings, provider & model allowlists, checksum validation, fail-closed invariants
├── auth.py            # Loopback-local or SHA-256 API-key principal resolution
├── container.py       # Shared dependency wiring (API, UI, evaluation)
├── domain/            # Pydantic models & enums
├── storage/           # SQLite WAL migrations & tenant-scoped repositories
├── ingestion/         # PDF, OCR-only image, webpage, YouTube, tokenizer chunker, bounded jobs
├── retrieval/         # FastEmbed dense (+ optional checksum verification), BM25, Hybrid RRF, cross-encoder
├── generation/        # Fixed async LLM clients (IP-pinned custom), router, strict XML prompts, citations, verification
├── web/               # IP-pinned SSRF-safe HTTP, search sanitizer, temporal & claim checks, chunk-level web provenance
├── services/          # IndexingService, SessionService, QueryService (warn/revise/abstain + stage token totals)
├── api/               # Thin FastAPI factory (/health, /ready, /api/v1/*) + upfront budget reservation
└── ui/                # Thin Streamlit client + markdown/image/URL sanitizer
```

See [`docs/architecture.md`](docs/architecture.md), [`docs/security.md`](docs/security.md), [`docs/evaluation.md`](docs/evaluation.md), [`docs/operations.md`](docs/operations.md), and [`docs/limitations.md`](docs/limitations.md).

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

All numbers below come directly from saved artifacts generated at commit `16a476a` (code tree hash `929eda2b29465448`, config hash `f35c09732e790458`, embedding model `BAAI/bge-small-en-v1.5`, `fastembed-1`, Windows-10 / Python 3.11.9 / 12 CPUs, concurrency `1`, `3` latency trials after warmup, retrieval-only latency excluding LLM/web fetch):

- `smoke_v1` (synthetic smoke only, hash `7fa456e4718b0e42`, 4 docs / 6 cases / 4 chunks): `hybrid` Recall@1 `1.0000`, Recall@5 `1.0000`, MRR `1.0000`, nDCG@5 `1.0000`, Abstention F1 `1.0000` ([`latest_smoke_report.md`](evaluation/results/latest_smoke_report.md)).
- `benchmark_v2` v2.1.0 (synthetic engineering benchmark, hash `eab4d6196f431624`, **76 docs / 156 cases / 104 chunks**, split 79 validation / 77 test).
- `benchmark_v3` v3.0.0 (synthetic real-format PDF/PNG/Markdown/web/conversation benchmark, hash `3e1c90539df71f5a`, **50 docs / 162 cases / 152 chunks / 18 conversation / 8 tenant-isolation**, split 81 validation / 81 test; `empty_or_ocr_pending=6` because Tesseract is absent on host).

| Dataset & Split | Strategy | Recall@1 | Recall@5 | MRR | nDCG@5 | Abstention F1 | Latency p50/p95/p99 (ms) | p95 std (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `benchmark_v2` val (`n=66` ans, `10` unans) | `hybrid` | 0.8864 | 1.0000 | 0.9659 | 0.9746 | 0.4615 | 16.89 / 22.32 / 23.51 | 0.57 |
| `benchmark_v2` val (`n=66` ans, `10` unans) | `hybrid_rerank` | 0.9091 | 1.0000 | 0.9773 | 0.9842 | 0.4615 | 19.06 / 26.36 / 30.21 | 0.46 |
| `benchmark_v2` test (`n=65` ans, `9` unans) | `hybrid` | 0.8846 | 1.0000 | 0.9769 | 0.9805 | 0.5000 | 17.37 / 21.64 / 23.53 | 0.72 |
| `benchmark_v3` val (`n=57` ans, `13` unans) | `hybrid` | 0.8596 | 0.9474 | 0.9181 | 0.9242 | 0.2500 | 15.66 / 19.53 / 20.79 | 0.81 |
| `benchmark_v3` val (`n=57` ans, `13` unans) | `hybrid_rerank` | 0.8596 | 0.9474 | 0.9211 | 0.9279 | 0.2500 | 17.60 / 27.62 / 43.76 | 2.72 |
| `benchmark_v3` test (`n=57` ans, `13` unans) | `hybrid` | 0.8333 | 0.9474 | 0.9035 | 0.9128 | 0.3333 | 14.77 / 18.05 / 19.17 | 0.57 |

**Important limitations:**
- Both `benchmark_v2` and `benchmark_v3` are synthetic corpora (not external human-annotated real-world datasets); all paired ablations (`hybrid` vs `bm25`, `hybrid` vs `dense`, `hybrid_rerank` vs `hybrid`) have 95% bootstrap CIs overlapping zero.
- On `benchmark_v3`, every non-temporal category reached `1.0000` Recall@5; the 3 `temporal` misses per split (`0.7000`, `n=10`) are web-only current-events queries with no local document source.
- Retrieval-only gating catches off-domain queries while preserving answerable recall, whereas adjacent entity-sharing unanswerables pass retrieval (hence `benchmark_v3` val Abstention F1 `0.2500`, test `0.3333`).
- **Web verification fixtures** (`mocked_search_and_http_boundary_no_oracle_ids`): `benchmark_v2` temporal accuracy `1.0000` / conflict F1 `1.0000`; `benchmark_v3` temporal accuracy `1.0000` (14 cases) / conflict F1 `0.8889` (precision `1.0000`, recall `0.8000`) / date coverage `0.5556` / authoritative rate `0.4444`.
- **Generation quality evaluation:** `not_run` (no LLM API keys or Ollama instance were available in this environment).
- **Human claim-entailment calibration:** `not_run` (`0/14` human-labelled rows in `evaluation/calibration/unlabelled_candidates.jsonl`). See [`docs/evaluation.md`](docs/evaluation.md).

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
