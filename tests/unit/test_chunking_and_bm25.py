"""Unit tests for token-bounded chunking, table preservation, BM25 inverted index, and index versioning."""

from __future__ import annotations

import numpy as np
import pytest
from tests.helpers import DeterministicTestEmbedder

from knowledge_radar.config import Settings
from knowledge_radar.domain.enums import ExtractionStatus, SourceType
from knowledge_radar.domain.models import ExtractedBlock, ExtractedDocument
from knowledge_radar.errors import EmbeddingIndexMismatchError
from knowledge_radar.ingestion.chunking import RegexTokenCounter, chunk_document, split_sentences
from knowledge_radar.retrieval.bm25 import BM25InvertedIndex, tokenize_bm25
from knowledge_radar.retrieval.embeddings import l2_normalize
from knowledge_radar.retrieval.hybrid import HybridRetriever
from knowledge_radar.storage.database import Database
from knowledge_radar.storage.repositories import (
    ChunkRepository,
    DocumentRepository,
    PrincipalRepository,
)


def test_split_sentences_preserves_abbreviations_and_decimals() -> None:
    text = "Dr. Smith measured 3.14 ms on release v2.4.1. See Fig. 2 for details."
    parts = split_sentences(text)
    assert len(parts) == 2
    assert "Dr. Smith" in parts[0]
    assert "3.14" in parts[0]
    assert "v2.4.1." in parts[0]


def test_chunking_enforces_strict_max_tokens_and_hard_splits() -> None:
    giant_sentence = " ".join(f"token{i}" for i in range(450))
    extracted = ExtractedDocument(
        source_type=SourceType.TEXT,
        logical_source_key="text:giant.txt",
        original_filename="giant.txt",
        title="Giant",
        content_hash="abc",
        raw_char_count=len(giant_sentence),
        page_count=1,
        parser_name="test",
        parser_version="1.0",
        status=ExtractionStatus.SUCCEEDED,
        blocks=[
            ExtractedBlock(
                element_type="paragraph",
                text=giant_sentence,
                page_number=1,
                section_path=["Section 1"],
                char_start=0,
                char_end=len(giant_sentence),
            )
        ],
    )
    counter = RegexTokenCounter()
    chunks = chunk_document(
        extracted,
        document_id="doc_1",
        document_version_id="ver_1",
        target_tokens=80,
        max_tokens=100,
        overlap_tokens=10,
        token_counter=counter,
    )
    assert len(chunks) >= 5
    for chunk in chunks:
        assert chunk.token_count <= 100
        assert counter.count(chunk.text) <= 100
        assert chunk.provenance.page_number == 1
        assert chunk.provenance.section_path == ["Section 1"]


def test_table_chunking_repeats_headers_and_preserves_provenance() -> None:
    rows = [[f"Model-{i}", f"{i * 10} GB", f"{i * 100} W"] for i in range(25)]
    extracted = ExtractedDocument(
        source_type=SourceType.PDF,
        logical_source_key="pdf:matrix.pdf",
        original_filename="matrix.pdf",
        title="Matrix",
        content_hash="tblhash",
        raw_char_count=1000,
        page_count=3,
        parser_name="pymupdf",
        parser_version="3.0.0",
        blocks=[
            ExtractedBlock(
                element_type="table",
                text="fallback",
                page_number=2,
                section_path=["Specs", "Hardware"],
                table_id="p2_t1",
                table_headers=["Accelerator", "Memory", "TDP"],
                table_rows=rows,
                char_start=10,
                char_end=500,
            )
        ],
    )
    chunks = chunk_document(
        extracted,
        document_id="doc_t",
        document_version_id="ver_t",
        target_tokens=90,
        max_tokens=120,
        overlap_tokens=10,
        token_counter=RegexTokenCounter(),
    )
    assert len(chunks) >= 2
    for chunk in chunks:
        assert "Columns: Accelerator, Memory, TDP" in chunk.text
        assert chunk.provenance.table_id == "p2_t1"
        assert chunk.provenance.page_number == 2
        assert chunk.provenance.section_path == ["Specs", "Hardware"]


def test_transcript_chunking_preserves_time_span() -> None:
    blocks = [
        ExtractedBlock(
            element_type="transcript",
            text=f"Segment {i} discussing distributed consensus.",
            start_time_seconds=float(i * 10),
            end_time_seconds=float(i * 10 + 9),
            char_start=i * 40,
            char_end=i * 40 + 39,
        )
        for i in range(5)
    ]
    extracted = ExtractedDocument(
        source_type=SourceType.YOUTUBE,
        logical_source_key="youtube:abc12345678",
        canonical_url="https://www.youtube.com/watch?v=abc12345678",
        title="Video",
        content_hash="ythash",
        raw_char_count=200,
        parser_name="youtube_transcript_api",
        parser_version="3.0.0",
        blocks=blocks,
    )
    chunks = chunk_document(
        extracted,
        document_id="doc_yt",
        document_version_id="ver_yt",
        target_tokens=100,
        max_tokens=150,
        overlap_tokens=10,
        token_counter=RegexTokenCounter(),
    )
    assert len(chunks) == 1
    assert chunks[0].provenance.start_time_seconds == 0.0
    assert chunks[0].provenance.end_time_seconds == 49.0


def test_bm25_inverted_index_exact_identifiers_and_postings() -> None:
    docs = [
        "Release advisory CVE-2025-4419 affects module KR-MOD-77B2 and fixes v2.4.1.",
        "Database storage relies on write-ahead logging and B-tree pages.",
        "General networking overview without specific patch codes.",
    ]
    idx = BM25InvertedIndex.build(docs)
    assert "cve-2025-4419" in idx.postings
    assert len(idx.postings["cve-2025-4419"]) == 1
    assert "kr-mod-77b2" in tokenize_bm25("Check KR-MOD-77B2 now")
    hits = idx.search("CVE-2025-4419 patch", top_k=2)
    assert hits and hits[0][0] == 0
    assert idx.search("unrelated astrophysics topic", top_k=2) == []


def test_l2_normalize_handles_zero_vector() -> None:
    zero = np.zeros(4, dtype=np.float32)
    assert np.allclose(l2_normalize(zero), zero)
    unit = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert abs(float(np.linalg.norm(unit)) - 1.0) < 1e-6


def test_embedding_index_version_mismatch_rejected() -> None:
    from knowledge_radar.domain.enums import AuthMode
    from knowledge_radar.domain.models import Principal
    from knowledge_radar.ingestion.service import IngestionRequest, IngestionService

    settings = Settings(auth_mode=AuthMode.LOCAL, database_path=":memory:")
    db = Database(":memory:")
    p_repo = PrincipalRepository(db)
    d_repo = DocumentRepository(db)
    c_repo = ChunkRepository(db)
    from knowledge_radar.storage.repositories import JobRepository

    j_repo = JobRepository(db)
    principal = Principal(
        principal_id="u1", tenant_id="t1", display_name="U1", auth_mode=AuthMode.LOCAL
    )
    emb_a = DeterministicTestEmbedder(dimension=32)
    emb_b = DeterministicTestEmbedder(dimension=64)
    emb_b.model_version = "test-2"

    svc_a = IngestionService(
        settings=settings,
        principal_repo=p_repo,
        document_repo=d_repo,
        chunk_repo=c_repo,
        job_repo=j_repo,
        embedding_provider=emb_a,
        token_counter=RegexTokenCounter(),
    )
    svc_a.ingest_sync(
        principal, IngestionRequest(filename="a.txt", file_bytes=b"Alpha beta gamma.")
    )

    svc_b = IngestionService(
        settings=settings,
        principal_repo=p_repo,
        document_repo=d_repo,
        chunk_repo=c_repo,
        job_repo=j_repo,
        embedding_provider=emb_b,
        token_counter=RegexTokenCounter(),
    )
    with pytest.raises(EmbeddingIndexMismatchError):
        svc_b.ingest_sync(
            principal, IngestionRequest(filename="b.txt", file_bytes=b"Delta epsilon zeta.")
        )

    retriever = HybridRetriever(settings=settings, store=c_repo, embedding_provider=emb_b)
    with pytest.raises(EmbeddingIndexMismatchError):
        retriever.retrieve(tenant_id="t1", query="alpha")

    svc_a.shutdown()
    svc_b.shutdown()
    db.close()


def test_tokenizer_missing_warns_explicitly_and_offset_quality_marked() -> None:
    from knowledge_radar.errors import DependencyUnavailableError
    from knowledge_radar.ingestion.chunking import resolve_token_counter

    counter, warn = resolve_token_counter(
        model_name="nonexistent/org-model-xyz",
        cache_dir="/nonexistent/cache",
        allow_approximate=True,
    )
    assert counter.is_approximate is True
    assert warn is not None and warn.code == "APPROXIMATE_TOKENIZER"

    with pytest.raises(DependencyUnavailableError):
        resolve_token_counter(
            model_name="nonexistent/org-model-xyz",
            cache_dir="/nonexistent/cache",
            allow_approximate=False,
        )

    long_text = " ".join(f"word{i}" for i in range(250))
    doc = ExtractedDocument(
        source_type=SourceType.TEXT,
        logical_source_key="text:off",
        title="Offsets",
        content_hash="h",
        raw_char_count=len(long_text),
        parser_name="test",
        parser_version="1",
        blocks=[
            ExtractedBlock(
                element_type="paragraph", text=long_text, char_start=0, char_end=len(long_text)
            )
        ],
    )
    chunks = chunk_document(
        doc,
        document_id="d",
        document_version_id="v",
        target_tokens=60,
        max_tokens=80,
        overlap_tokens=10,
        token_counter=counter,
    )
    assert len(chunks) >= 3
    assert any(c.provenance.offset_quality == "approximate" for c in chunks)
