# Changelog

## 2.0.0-rc1 — Audit Remediation, Security Hardening, Identity Fixes & Expanded Evaluation

Release candidate status because live LLM generation evaluation remains `not_run` (no provider credentials/Ollama available) and human-labelled claim-entailment calibration has not yet been conducted.

### Release Gates & Dependencies
- Fixed all 22 mypy errors across 10 modules (pinned HTTPS connection, optional SDK imports, PyMuPDF iteration/bboxes, Pillow types, FastEmbed constructors, `EmbeddingProvider.dimension` property, Streamlit warning variable).
- Upgraded `pillow>=13.0.0,<14.0.0` in `pyproject.toml` and regenerated `uv.lock`; clean `pip-audit` passes with zero vulnerabilities.
- Updated `Dockerfile` to install strictly from `uv.lock` via pinned `ghcr.io/astral-sh/uv:0.12.13` with fail-closed production defaults (`KR_ENV=production`, `KR_AUTH_MODE=api_key`, `KR_ALLOW_BYOK=false`).
- Extended CI with README/report metric consistency check and Docker build + startup smoke tests.

### Data-Loss, Identity & Lifecycle Fixes
- New file uploads now receive unique logical source keys instead of filename-based keys so two different `policy.md` files coexist; updating/versioning requires explicit `document_id`.
- Webpage canonicalization accepts `<link rel="canonical">` only on the same registrable site (keeping shared-hosting subdomains isolated), stores `fetched_url`, `final_url`, `claimed_canonical_url`, and separates `published_at` from `modified_at`.
- Wired `GET /api/v1/documents/{document_id}/versions` and `DELETE /api/v1/jobs/{job_id}` (with cancel race fix before commit and Streamlit UI exposure).

### Security & Transport Hardening
- Failed closed on `KR_ALLOW_BYOK=false`, `KR_ALLOW_ARBITRARY_MODELS=false`, `KR_ALLOW_LOCAL_CUSTOM_PROVIDER=false`, `KR_ALLOW_NONSTANDARD_WEB_PORTS=false`, and enforced production key-length/auth startup invariants plus upfront `403` enforcement in `QueryService`.
- Replaced unused cookie-only CSRF stub with local-mode `Origin`/`Referer` + required `X-KR-Local-Request: 1` (or `X-KR-Local-Secret` when `KR_CSRF_SECRET` is configured).
- Hardened Streamlit with non-loopback bind guardrail, principal-switch state wipe, bounded upload reads, background job polling/cancel, and markdown image-scheme sanitization.
- Routed admin `CUSTOM` LLM provider through IP-pinned `SafeHTTPClient.post_json` (single DNS resolution).
- Escaped all XML prompt attributes, neutralized boundary tags, moved prior turns into `<untrusted_conversation_history trusted="false">`, and stripped invalid `[E#]` citations while flagging them.
- Added total fetch deadlines, port `80`/`443` policy, header/decompression-bomb caps, IDNA normalization, and HTTPS-downgrade rejection in `SafeHTTPClient`.

### AI Behavior, Ingestion & Provenance
- Fixed temporal classifier so generic verbs (`explain`, `describe`) never cancel explicit freshness signals; handled historical `"as of YYYY"` scoping; gated optional LLM classifier behind `KR_ENABLE_TEMPORAL_LLM_CLASSIFIER`.
- Replaced `(referring to: ...)` query-rewrite appending with structured entity, possessive/subject pronoun, ellipsis, comparison, and return-to-topic rewriting.
- Upgraded `WebVerifier` to chunk full pages with BM25 selection, sanitize search queries before DuckDuckGo, tighten heuristic authority (no blanket `docs.*`/`.edu`), and compare sentence pairs across chunks rather than first lines.
- Parallelized claim verification with bounded concurrency and explicit self-verification bias warnings.
- Wired configured embedding cache tokenizer into chunking with explicit `APPROXIMATE_TOKENIZER` warnings (no silent regex fallback), added PDF bboxes/link targets/offset quality, merged PDF OCR with native text/tables under timeouts, removed global `Image.MAX_IMAGE_PIXELS` mutation, handled multi-frame images, strictly parsed YouTube hostnames with caps, handled invalid charsets, enforced strict UTF-8 text uploads, offloaded blocking API calls to threads, and added optimistic index-version checks to reindexing.

### Evaluation & Dead-Code Cleanup
- Fixed generation citation metric bug (uses stable document identity instead of display title).
- Expanded `generation_runner.py` to score unanswerables/ambiguous, temporal web fixtures, multi-surface injections, numeric/date facts, and stage-based failure taxonomy.
- Expanded `benchmark_v2` to v2.1.0 (`76` docs, `156` cases: `79` val / `77` test) with zero leakage, LF-normalized dataset hashing, expanded config hash, `EvaluationRunRepository` persistence (`--record-db`), and `python -m evaluation.report --check-readme`.
- Removed unused `ChunkRepository.get_index_metadata`, `AppContainer.eval_repo`, `VisionProvider`, and `LLMRouter.complete(..., fallbacks=...)`.
- Re-calibrated hybrid retrieval gate on validation only (`F1` `0.1818` -> `0.4615` on `benchmark_v2` val with `66/66` answerables preserved).

## 2.0.0 (Prior Baseline `243753e`) — Architecture, Retrieval & Evaluation Overhaul

- Migrated to `src/knowledge_radar/` with `pyproject.toml`, `uv.lock`, FastAPI `/api/v1`, single Streamlit UI, SQLite WAL + NumPy exact search (removed ChromaDB, CRC32 hash vectors, duplicate apps/templates, evaluation-only adapters, extractive sentence-copy scripts, and hardcoded badges).
