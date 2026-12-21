# Changelog

## 2.0.0-rc1 (Update `3b40b6a`) — Evidence Integrity, Split-Specific Corpora & Blind Calibration

Remains **`2.0.0-rc1`** because live LLM generation evaluation (`not_run`) and blind human claim-entailment calibration (`0/105` rows human-labelled, `not_run`) remain blocked.

- Enforced `corpus_mode: split_specific` in `benchmark_v3` v3.1.0 (`documents_manifest.json`), `validate.py`, `retrieval_runner.py`, and `generation_runner.py`; added disjoint split leakage test.
- Separated temporal routing (`requires_web`, `local_relevant_sources`, `web_fixture_id`, `expected_temporal_intent`, `answerable_from_local`) from local retrieval scoring.
- Separated binary Tesseract OCR cases (`ocr_binary`) and visual-chart abstention (`visual_chart`) from OCR-noisy Markdown (`ocr_noisy_markdown`); added Tesseract OCR evaluation + SBOM (`release-requirements.txt`) artifact upload to GitHub Actions CI.
- Added `evaluation/runners/conversation_runner.py` and `evaluation/runners/isolation_runner.py` wired into `scripts/run_evaluation.py` and `evaluation/report.py`.
- Expanded blind dual-annotator calibration packet to `105` pairs (`annotator_a_blind.jsonl`, `annotator_b_blind.jsonl`, zero label leakage) with separate `private_generator_manifest.jsonl`.
- Computed token reservation from configured evidence/history/output/verification/revision bounds (`Settings.computed_tokens_reserve_per_query()`).
- Added `release_tree_hash` (including `Dockerfile`, `.github/workflows/ci.yml`, `.env.example`) and upgraded `evaluation/report.py --check-readme` to parse structured Markdown table rows including latencies.

## 2.0.0-rc1 (Update `16a476a`) — Release Readiness Hardening, Benchmark v3 & Provenance

Remains **`2.0.0-rc1`** because live LLM generation evaluation (`not_run`, no provider keys/Ollama) and human claim-entailment calibration (`not_run`, `0/14` rows human-labelled) are incomplete.

- Added `VerificationPolicy` (`warn`, `revise`, `abstain`) with one bounded revision pass, summed first/second-pass verification tokens, and per-stage token accounting (`QueryResult.stage_token_usage`: `temporal_classifier`, `generation`, `revision`, `verification`).
- Upgraded `TenantUsageTracker` to atomic pre-call concurrency + estimated token reservation with post-call reconciliation (conservative fallback estimate when provider omits usage; documented single-process scope).
- Preserved chunk-level web provenance (`WebVerifier.to_evidence_items_from_chunks`: section path, offsets, `fetched_url`, `claimed_canonical_url`, `web_content_hash`, `token_count_approximate`) wired to the configured embedding tokenizer.
- Added optional cached model SHA-256 checksum verification (`KR_EMBEDDING_CHECKSUMS_JSON`, validated in `Settings` and failing closed without caching the model object on mismatch).
- Added `benchmark_v3` v3.0.0 (`50` docs including real binary multi-page PDFs with tables, scanned PDFs, PNG OCR/charts, same-filename pairs, long docs, web spoof fixtures; `162` cases, `18` conversation cases, `8` tenant-isolation cases) without altering `benchmark_v2`.
- Added `evaluation/calibration/` schema, labelling guide, unlabelled candidate rows (`0/14` human labels), and `calibration_runner.py` (`cohens_kappa`, returns `not_run` honestly without human labels).
- Added `structured_claim_metrics` (value+unit parsing including compound engineering units), `estimate_cost_usd` (`cost_unknown` / `local_compute_only`), and policy-outcome `classify_injection_outcome` in `evaluation/metrics.py`.
- Added `code_tree_hash`, warmup exclusion, repeated latency trials (`p95 std`), and `per_category_recall_at_5` in `retrieval_runner.py`; tightened `evaluation/report.py --check-readme` to validate both `README.md` and `docs/evaluation.md` (hashes, counts, metrics, generation status, web fixture mode, version, and latencies).
- Added `scripts/benchmark_scale.py` measuring exact NumPy cosine search and SQLite WAL cold load / RAM at 1k, 10k, and 50k chunks (`docs/operations.md`), plus targeted failure-path, concurrency, migration, backup/restore, and guardrail tests (`tests/unit/test_hardening_and_policies.py`).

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
