# Operations, Recovery, Supply Chain, and Scale Ceiling

## Storage & Architecture Boundary

Knowledge Radar uses **SQLite in WAL mode** as the single system of record for principals, documents, document versions, chunks, `float32` normalized embeddings, sessions, turns, ingestion jobs, and evaluation run metadata. Dense search is exact NumPy cosine similarity (`matrix @ query_vec`); lexical search is an in-memory inverted-index BM25 rebuilt per tenant index version. ChromaDB is intentionally not used.

## Measured Exact-Search Scale Ceiling

Measured with `uv run python scripts/benchmark_scale.py` (`dim=384` synthetic `float32` unit vectors, 60 warmed query scans, 4 concurrent SQLite WAL reader threads on Windows host):

| Chunks | Matrix RAM | Peak Traced Load RAM | DB Size | Insert Rate | Cold Load Time | Cosine Scan p50/p95/p99 (ms) | 4-Reader WAL Time |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 1,000 | 1.46 MB | 9.13 MB | 4.21 MB | 9,053.7 /s | 241.44 ms | 0.09 / 0.11 / 0.20 | 16.50 ms |
| 10,000 | 14.65 MB | 91.23 MB | 41.00 MB | 7,930.0 /s | 2,884.30 ms | 1.90 / 2.48 / 2.77 | 65.62 ms |
| 50,000 | 73.24 MB | 456.89 MB | 204.77 MB | 8,266.5 /s | 15,302.41 ms | 9.79 / 11.37 / 11.90 | 745.23 ms |

- **Observed bottleneck:** In-memory exact cosine math stays under 12 ms p99 at 50k chunks; the limiting factor is cold loading chunks/JSON provenance from SQLite (`15.3 s` and `456.9 MB` peak traced memory at 50k chunks).
- **Recommended single-tenant ceiling:** Up to ~20,000 chunks (the default `KR_MAX_TENANT_CHUNKS`). Migrate behind the `VectorChunkStore` interface to Qdrant or pgvector when tenant corpora exceed ~50k chunks, cold-load RAM/time breaks startup SLAs, or multi-worker deployments require shared rate/token budgets.
- **Process-local limits:** `SlidingWindowRateLimiter` and `TenantUsageTracker` are atomic within a single Python process using pre-call token reservation and post-call reconciliation. Multi-worker deployments require a shared budget store (e.g., Redis or SQLite ledger).

## SQLite WAL Backup & Restore

Never copy only the `.db` file while the app is writing in WAL mode. Use SQLite's online backup API:

```bash
python -c "import sqlite3; src=sqlite3.connect('data/knowledge_radar.db'); dst=sqlite3.connect('backup/knowledge_radar.db'); src.backup(dst); dst.close(); src.close()"
```

To restore into a fresh container or data directory:

1. Stop the API / Streamlit process.
2. Copy `backup/knowledge_radar.db` to `data/knowledge_radar.db` (remove any stale `-wal` / `-shm` sidecar files before starting).
3. Start the service and verify `/ready` returns HTTP `200` and document counts match.
4. Preserve the matching `KR_EMBEDDING_CACHE_DIR`, `.env` configuration (outside Git), and `evaluation/results/` artifacts separately.

## Schema Migrations & Rollback

- Schema version is tracked in `schema_migrations` (`SCHEMA_V1`, version `1`).
- Databases created by commits `243753e` and `85757e4` use the same `SCHEMA_V1`; reopening with `Database(...)` is idempotent and preserves existing rows (verified by `test_sqlite_migration_idempotency_and_wal_backup_restore`).
- Rollback strategy: always take an online SQLite backup before deploying a future migration version, then restore that backup if reverting code.

## Supply Chain & Reproducibility

- **Python dependencies:** Locked in `uv.lock` and installed with `uv sync --frozen --no-dev --extra ui` inside `Dockerfile`.
- **SBOM / dependency inventory:** Generate an exact release inventory with:
  ```bash
  uv export --frozen --no-dev --extra ui --format requirements-txt > release-requirements.txt
  ```
- **Model checksum verification:** FastEmbed downloads are cached at `KR_EMBEDDING_CACHE_DIR`. Operators can pin expected SHA-256 digests via `KR_EMBEDDING_CHECKSUMS_JSON` (e.g., `'{"model.onnx":"<64-hex-sha256>"}'`). Loading fails closed with `DependencyUnavailableError` and does not cache the model object if verification fails. By default, checksums are optional so fresh local clones can download the upstream model once; production deployments requiring strict supply-chain pinning must populate `KR_EMBEDDING_CHECKSUMS_JSON`.
- **Docker base images:** `Dockerfile` pins `python:3.11-slim` and `ghcr.io/astral-sh/uv:0.12.13` by tag rather than registry digest. Accepted risk owner: repository maintainers; rationale: digest pinning without automated Dependabot/Renovate refresh causes stale unpatched OS base layers. CI rebuilds and smoke-tests the container on every push and exports `release-requirements.txt` as a build artifact.

## Structured Observability

JSON logs emit `request_id`, `tenant_id`, stage latencies, provider/model, verification status, abstention reason, and error codes while redacting secrets and never logging API keys or full private document bodies. Token usage is tracked per stage (`temporal_classifier`, `generation`, `revision`, `verification`) in `QueryResult.stage_token_usage` and summed in `token_usage` (leaving unavailable provider counts `null`, never fabricated word counts).
