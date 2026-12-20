# Architecture

Knowledge Radar uses a single service layer (`src/knowledge_radar/`) shared by FastAPI (`api/`), Streamlit (`ui/`), and the evaluation runners (`evaluation/runners/`). There are no duplicate apps, forwarding facades, or evaluation-only retrieval implementations.

## Data Flow

```mermaid
flowchart LR
    U[Authenticated Principal] --> API[FastAPI /api/v1 or Streamlit UI]
    API --> ING[IngestionService bounded pool]
    ING --> EXT[PDF / Image OCR / Webpage / YouTube / Text]
    EXT --> CHK[Token-bounded Structure Chunker]
    CHK --> EMB[FastEmbed BAAI/bge-small-en-v1.5]
    EMB --> DB[(SQLite WAL: docs, versions, float32 chunks, sessions, jobs)]

    API --> QS[QueryService]
    QS --> SESS[SessionService rewrite & topic change]
    QS --> TEMP[Temporal Intent Classifier]
    QS --> RET[HybridRetriever: Dense cosine + Inverted BM25 + RRF]
    DB --> RET
    TEMP -->|if temporal| WEB[Search discovery -> SafeHTTPClient fetch]
    RET --> GATE[Calibrated Threshold + Abstention Gate]
    WEB --> PROMPT[Trust-bounded XML Evidence Prompt]
    GATE --> PROMPT
    PROMPT --> LLM[LLMRouter: fixed endpoints, retries, circuit breaker]
    LLM --> CIT[Citation Validation + Optional Entailment Verifier]
    CIT --> DB
```

## Key Design Choices

1. **SQLite WAL + NumPy exact cosine search:** Avoids an unused external vector database (ChromaDB removed). Embeddings are stored as `float32` BLOBs alongside `embedding_model`, `embedding_version`, and `embedding_dim`. Mixing incompatible versions raises `EmbeddingIndexMismatchError` until `POST /api/v1/reindex` runs.
2. **Inverted-index BM25 + RRF (`k=60`):** `BM25InvertedIndex` visits only matching posting lists and preserves compound identifiers (`CVE-2025-4419`, `v2.4.1`, `KR-MOD-77B2`). Tenant indices live in a bounded LRU cache invalidated automatically when `tenant_index_state.index_version` increments.
3. **Provenance end-to-end:** Extraction emits `ExtractedBlock` objects containing page, section path, table ID/headers/rows, figure ID, transcript start/end seconds, char offsets, and OCR confidence. Chunking carries every field into `Provenance`, which citation validation maps back to `[E#]` IDs.
4. **Honest degradation:** Missing Tesseract, missing vision model, missing captions, missing provider token usage, truncated output (`finish_reason == "length"`), and absent entailment verification all surface explicit warnings/statuses (`partial`, `not_verified`, `null` token usage, `provider_unavailable`).
5. **Single configuration object:** `Settings` defines chunking, retrieval, abstention thresholds, and prompt version used identically by production and evaluation, hashed into `retrieval_config_hash()`.
6. **Optional cross-encoder reranking:** `FastEmbedCrossEncoderReranker` wraps `Xenova/ms-marco-MiniLM-L-6-v2` behind `KR_RERANKER_ENABLED` (default `false`; validation CI overlapped zero).
