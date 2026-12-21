# Architecture

Knowledge Radar uses a single service layer (`src/knowledge_radar/`) shared by FastAPI (`api/`), Streamlit (`ui/`), and the evaluation runners (`evaluation/runners/`). There are no duplicate apps, forwarding facades, or evaluation-only retrieval implementations.

## Data Flow

```mermaid
flowchart LR
    U[Authenticated Principal] --> API[FastAPI /api/v1 or Streamlit UI]
    API --> ING[IngestionService bounded pool]
    ING --> EXT[PDF / OCR-only Image / Webpage / YouTube / Text]
    EXT --> CHK[Tokenizer-aware Structure Chunker]
    CHK --> EMB[FastEmbed BAAI/bge-small-en-v1.5]
    EMB --> DB[(SQLite WAL: docs, versions, float32 chunks, sessions, jobs)]

    API --> QS[QueryService]
    QS --> SESS[SessionService structured entity rewrite]
    QS --> TEMP[Temporal Intent Classifier]
    QS --> RET[HybridRetriever: Dense cosine + Inverted BM25 + RRF]
    DB --> RET
    TEMP -->|if temporal| WEB[Minimized Search -> SafeHTTPClient -> Chunked BM25]
    RET --> GATE[Calibrated Two-Signal Abstention Gate]
    WEB --> PROMPT[Escaped XML Trust-Bounded Prompt]
    GATE --> PROMPT
    PROMPT --> LLM[LLMRouter: fixed allowlist, IP-pinned custom, retries, circuit breaker]
    LLM --> CIT[Citation Stripping/Validation + Optional Concurrent Verifier]
    CIT --> DB
```

## Key Design Choices

1. **SQLite WAL + NumPy exact cosine search (no external vector DB):** SQLite is the single transactional system of record for principals/tenants, documents, document versions, chunks, sessions, turns, ingestion jobs, index state, and optional evaluation runs (`EvaluationRunRepository` via `scripts/run_evaluation.py --record-db`). Embeddings are stored as normalized `float32` BLOBs alongside `embedding_model`, `embedding_version`, and `embedding_dim`. Mixing incompatible versions raises `EmbeddingIndexMismatchError` until `POST /api/v1/reindex` completes inside a version-checked transaction. `VectorChunkStore` isolates the storage boundary so Qdrant or pgvector can replace exact search later once measured scale triggers are crossed.
2. **Explicit document identity:** New file uploads always create a new logical document ID (`pdf:<uuid>`, `image:<uuid>`, `text:<uuid>`). Updating/versioning an existing document requires an explicit `document_id` (or `logical_source_override`). Exact duplicate content deduplicates by `tenant_id + SHA-256(content) + parser_version`. Webpages use the validated fetched final URL (accepting `<link rel="canonical">` only on the same registrable site).
3. **Inverted-index BM25 + RRF (`k=60`):** `BM25InvertedIndex` visits only matching posting lists and preserves compound identifiers (`CVE-2025-4419`, `v2.4.1`, `KR-MOD-77B2`). Tenant indices live in a bounded LRU cache invalidated automatically when `tenant_index_state.index_version` increments.
4. **Provenance end-to-end:** Extraction preserves page, section path, table ID/headers/rows, figure ID, PDF bounding boxes, HTTP link targets, transcript start/end seconds, separate `published_at`/`modified_at`/`fetched_at` dates, OCR confidence, and `offset_quality` (`exact` vs `approximate` for overlaps/hard splits).
5. **Tokenizer honesty:** `resolve_token_counter` loads the embedding model's cached HuggingFace `tokenizer.json` with bounded LRU caching; if absent, ingestion emits `APPROXIMATE_TOKENIZER` rather than silently mislabelling regex word counts as exact tokens.
6. **Optional cross-encoder reranking:** `FastEmbedCrossEncoderReranker` wraps `Xenova/ms-marco-MiniLM-L-6-v2` behind `KR_RERANKER_ENABLED` (default `false`; validation ablation CI overlapped zero).
7. **Honest degradation:** Missing Tesseract, OCR-only images (`VISUAL_CONTENT_NOT_ANALYZED`), missing captions, non-JS webpages, missing provider token usage (`null`), truncated output (`finish_reason == "length"`), and absent entailment verification (`not_verified`) all surface explicit warnings or statuses.
