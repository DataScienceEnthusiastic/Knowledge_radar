"""Integration tests: persistence, dedup/versioning, extraction, hybrid retrieval, jobs, and sessions."""

from __future__ import annotations

import asyncio
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf
import pytest
from PIL import Image
from tests.helpers import (
    DeterministicTestEmbedder,
    FakeHTTPFetcher,
    FakeLLMClient,
    make_regex_token_counter,
)

from knowledge_radar.config import Settings
from knowledge_radar.container import build_container
from knowledge_radar.domain.enums import AuthMode, JobStatus, QueryStatus
from knowledge_radar.domain.models import TokenUsage
from knowledge_radar.errors import PayloadTooLargeError
from knowledge_radar.ingestion.image import extract_image
from knowledge_radar.ingestion.pdf import extract_pdf
from knowledge_radar.ingestion.service import IngestionRequest
from knowledge_radar.ingestion.webpage import extract_webpage
from knowledge_radar.ingestion.youtube import extract_youtube
from knowledge_radar.web.safe_http import SafeHTTPResponse


def _make_pdf_bytes(pages: list[str], *, two_column: bool = False) -> bytes:
    doc = pymupdf.open()
    for content in pages:
        page = doc.new_page(width=612, height=792)
        if two_column:
            page.insert_text((40, 80), "Left line 1 alpha", fontsize=11)
            page.insert_text((40, 110), "Left line 2 beta", fontsize=11)
            page.insert_text((340, 80), "Right line 1 gamma", fontsize=11)
            page.insert_text((340, 110), "Right line 2 delta", fontsize=11)
        else:
            page.insert_text((50, 70), "1. Overview", fontsize=16)
            page.insert_text((50, 110), content, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.mark.integration
def test_persistence_across_restart_and_dedup_versioning(tmp_path: Path) -> None:
    db_path = str(tmp_path / "kr.db")
    settings = Settings(
        auth_mode=AuthMode.LOCAL,
        database_path=Path(db_path),
        min_dense_score=0.2,
        min_bm25_score=1.5,
    )
    embedder = DeterministicTestEmbedder(dimension=64)

    c1 = build_container(
        settings,
        db_path=db_path,
        embedding_provider=embedder,
        token_counter=make_regex_token_counter(),
    )
    principal = c1.authenticator.local_principal()

    content_v1 = b"Project Helios achieved 142 microseconds T1 relaxation time."
    j1 = c1.indexing_service.ingest_sync(
        principal, IngestionRequest(filename="helios.txt", file_bytes=content_v1)
    )
    assert j1.status == JobStatus.SUCCEEDED
    assert not j1.deduplicated
    doc_id = j1.document_id

    # Same content, different filename -> deduplicated!
    j_dup = c1.indexing_service.ingest_sync(
        principal, IngestionRequest(filename="helios_copy.txt", file_bytes=content_v1)
    )
    assert j_dup.deduplicated
    assert j_dup.document_id == doc_id

    # Same filename AND exact same byte length, different content -> new version created!
    content_v2 = b"Project Helios achieved 299 microseconds T1 relaxation time."
    assert len(content_v2) == len(content_v1)
    j_v2 = c1.indexing_service.ingest_sync(
        principal, IngestionRequest(filename="helios.txt", file_bytes=content_v2)
    )
    assert not j_v2.deduplicated
    assert j_v2.document_id == doc_id
    doc_after = c1.indexing_service.get_document(principal, doc_id)  # type: ignore[arg-type]
    assert doc_after.version_number == 2
    c1.close()

    # Recreate fresh container -> data persists across restart and serves v2 only!
    llm = FakeLLMClient(
        reply="Project Helios reached 299 microseconds [E1].",
        token_usage=TokenUsage(prompt_tokens=None, completion_tokens=None, total_tokens=None),
    )
    c2 = build_container(
        settings,
        db_path=db_path,
        embedding_provider=embedder,
        token_counter=make_regex_token_counter(),
        default_llm_client=llm,
    )
    res = asyncio.run(
        c2.query_service.answer(principal, "Helios T1 relaxation time", allow_web_search=False)
    )
    assert res.status == QueryStatus.ANSWERED
    assert "299" in res.evidence[0].text
    assert "142" not in res.evidence[0].text
    assert res.token_usage.total_tokens is None  # Never fakes word count as tokens.
    assert res.citations and res.citations[0].valid
    c2.close()


@pytest.mark.integration
def test_hybrid_retrieval_exact_id_paraphrase_and_abstention(tmp_path: Path) -> None:
    db_path = str(tmp_path / "hybrid.db")
    settings = Settings(
        auth_mode=AuthMode.LOCAL,
        database_path=Path(db_path),
        min_dense_score=0.55,
        min_bm25_score=1.5,
    )
    embedder = DeterministicTestEmbedder(
        dimension=128,
        synonym_groups=[{"car", "automobile", "vehicle"}, {"quorum", "consensus", "agreement"}],
    )
    c = build_container(
        settings,
        db_path=db_path,
        embedding_provider=embedder,
        token_counter=make_regex_token_counter(),
    )
    p = c.authenticator.local_principal()

    c.indexing_service.ingest_sync(
        p,
        IngestionRequest(
            filename="advisory.txt", file_bytes=b"Patch CVE-2025-4419 fixes KR-MOD-77B2 overflow."
        ),
    )
    c.indexing_service.ingest_sync(
        p,
        IngestionRequest(
            filename="fleet.txt", file_bytes=b"Every automobile requires annual brake inspection."
        ),
    )
    for i in range(4):
        c.indexing_service.ingest_sync(
            p,
            IngestionRequest(
                filename=f"irrel_{i}.txt",
                file_bytes=f"Botanical catalog entry {i} about orchids.".encode(),
            ),
        )

    # Exact identifier via BM25 + dense hybrid path exposes diagnostics.
    id_out = c.retriever.retrieve(tenant_id=p.tenant_id, query="CVE-2025-4419", strategy="hybrid")
    assert not id_out.insufficient_evidence
    assert id_out.evidence[0].provenance.original_filename == "advisory.txt"
    assert id_out.diagnostics[0].bm25_rank == 1
    assert id_out.diagnostics[0].rrf_score > 0
    # Irrelevant botanical files must NOT be forced into context!
    assert all("irrel_" not in (e.provenance.original_filename or "") for e in id_out.evidence)

    # Paraphrase query hits via semantic embedding similarity.
    para_out = c.retriever.retrieve(
        tenant_id=p.tenant_id, query="vehicle inspection", strategy="hybrid"
    )
    assert not para_out.insufficient_evidence
    assert para_out.evidence[0].provenance.original_filename == "fleet.txt"

    # Unrelated query abstains cleanly!
    unrel = c.retriever.retrieve(
        tenant_id=p.tenant_id, query="Reykjavik rainfall November 1984", strategy="hybrid"
    )
    assert unrel.insufficient_evidence
    assert unrel.evidence == []
    c.close()


@pytest.mark.integration
def test_truncated_output_flagged_partial(tmp_path: Path) -> None:
    db_path = str(tmp_path / "trunc.db")
    settings = Settings(
        auth_mode=AuthMode.LOCAL,
        database_path=Path(db_path),
        min_dense_score=0.2,
        min_bm25_score=1.5,
    )
    llm = FakeLLMClient(reply="Incomplete answer [E1]", finish_reason="length")
    c = build_container(
        settings,
        db_path=db_path,
        embedding_provider=DeterministicTestEmbedder(dimension=64),
        token_counter=make_regex_token_counter(),
        default_llm_client=llm,
    )
    p = c.authenticator.local_principal()
    c.indexing_service.ingest_sync(
        p, IngestionRequest(filename="d.txt", file_bytes=b"Raft uses leader election timeouts.")
    )
    res = asyncio.run(c.query_service.answer(p, "Raft leader election", allow_web_search=False))
    assert res.status == QueryStatus.PARTIAL_TRUNCATED
    assert any("truncated" in w.lower() for w in res.warnings)
    c.close()


@pytest.mark.integration
def test_background_job_idempotency_and_concurrent_sessions(tmp_path: Path) -> None:
    db_path = str(tmp_path / "jobs.db")
    settings = Settings(
        auth_mode=AuthMode.LOCAL,
        database_path=Path(db_path),
        min_dense_score=0.2,
        min_bm25_score=1.5,
        session_max_turns=3,
    )
    c = build_container(
        settings,
        db_path=db_path,
        embedding_provider=DeterministicTestEmbedder(dimension=64),
        token_counter=make_regex_token_counter(),
        default_llm_client=FakeLLMClient(reply="Answer [E1]."),
    )
    p = c.authenticator.local_principal()

    job1 = c.indexing_service.submit_ingestion(
        p,
        IngestionRequest(
            filename="jobdoc.txt",
            file_bytes=b"Async ingestion test payload.",
            idempotency_key="idem-1",
        ),
    )
    job2 = c.indexing_service.submit_ingestion(
        p,
        IngestionRequest(
            filename="jobdoc.txt",
            file_bytes=b"Async ingestion test payload.",
            idempotency_key="idem-1",
        ),
    )
    assert job1.job_id == job2.job_id

    deadline = time.monotonic() + 5.0
    final_job = job1
    while time.monotonic() < deadline:
        final_job = c.indexing_service.get_job(p, job1.job_id)
        if final_job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED):
            break
        time.sleep(0.05)
    assert final_job.status == JobStatus.SUCCEEDED

    # Concurrent session turns do not corrupt state and enforce max_turns=3.
    sess = c.session_service.get_or_create(p, "concurrent-sess")

    def _ask(i: int) -> None:
        asyncio.run(
            c.query_service.answer(
                p,
                f"Async ingestion payload {i}",
                session_id=sess.session_id,
                allow_web_search=False,
            )
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_ask, range(5)))

    stored, turns = c.session_service.get_history(p, sess.session_id)
    assert stored.turn_count <= 3
    assert len(turns) <= 3
    c.close()


def test_pdf_two_column_order_page_limit_and_image_limitations() -> None:
    two_col_pdf = _make_pdf_bytes([""], two_column=True)
    extracted = extract_pdf(two_col_pdf, filename="two_col.pdf")
    texts = [b.text for b in extracted.blocks]
    left_idx = next(i for i, t in enumerate(texts) if "Left line 2" in t)
    right_idx = next(i for i, t in enumerate(texts) if "Right line 1" in t)
    assert left_idx < right_idx

    with pytest.raises(PayloadTooLargeError):
        extract_pdf(_make_pdf_bytes(["p1", "p2", "p3"]), max_pages=2)

    # Blank image without vision provider emits explicit limitation warning.
    buf = io.BytesIO()
    Image.new("RGB", (200, 100), color="white").save(buf, format="PNG")
    img_res = extract_image(buf.getvalue(), filename="chart.png")
    codes = {w.code for w in img_res.warnings}
    assert "VISUAL_CONTENT_NOT_ANALYZED" in codes or "OCR_UNAVAILABLE" in codes


def test_webpage_dedup_dates_and_youtube_captions_warnings() -> None:
    url = "https://example.org/article"
    html = (
        b"<html><head><title>Test Article</title>"
        b'<meta property="article:published_time" content="2025-02-14">'
        b'<link rel="canonical" href="https://example.org/article"></head>'
        b"<body><nav>Menu noise</nav><article><h1>Main Title</h1>"
        b"<ul><li><p>Nested list paragraph item.</p></li></ul>"
        b"<p>Nested list paragraph item.</p>"
        b"<table><tr><th>Name</th><th>Val</th></tr><tr><td>A</td><td>10</td></tr></table>"
        b"</article></body></html>"
    )
    fetcher = FakeHTTPFetcher(
        {
            url: SafeHTTPResponse(
                url=url,
                status_code=200,
                headers={"etag": '"e1"'},
                body=html,
                content_type="text/html",
            )
        }
    )
    web_doc = extract_webpage(url, fetcher)
    assert web_doc.published_at == "2025-02-14"
    assert web_doc.etag == '"e1"'
    texts = [b.text for b in web_doc.blocks]
    assert sum("Nested list paragraph item." in t for t in texts) == 1
    assert all("Menu noise" not in t for t in texts)
    assert any(
        b.element_type == "table" and b.table_headers == ["Name", "Val"] for b in web_doc.blocks
    )

    def _fake_transcript(video_id: str, langs: list[str]):
        return ([{"text": "Hello world", "start": 12.5, "duration": 4.0}], "en", True)

    yt_doc = extract_youtube(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        transcript_fetcher=_fake_transcript,
    )
    assert yt_doc.blocks[0].start_time_seconds == 12.5
    assert yt_doc.blocks[0].end_time_seconds == 16.5
    assert any(w.code == "AUTO_GENERATED_CAPTIONS" for w in yt_doc.warnings)
