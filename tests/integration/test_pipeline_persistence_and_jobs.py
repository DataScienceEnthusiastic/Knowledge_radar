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

    # Same filename AND exact same byte length, different content WITHOUT document_id -> NEW document (no overwrite!).
    content_v2 = b"Project Helios achieved 299 microseconds T1 relaxation time."
    assert len(content_v2) == len(content_v1)
    j_new = c1.indexing_service.ingest_sync(
        principal, IngestionRequest(filename="helios.txt", file_bytes=content_v2)
    )
    assert not j_new.deduplicated
    assert j_new.document_id != doc_id
    c1.indexing_service.delete_document(principal, j_new.document_id)  # type: ignore[arg-type]

    # Explicit document_id update creates version 2 of the target document!
    j_v2 = c1.indexing_service.ingest_sync(
        principal,
        IngestionRequest(filename="helios.txt", file_bytes=content_v2, document_id=doc_id),
    )
    assert not j_v2.deduplicated
    assert j_v2.document_id == doc_id
    doc_after = c1.indexing_service.get_document(principal, doc_id)  # type: ignore[arg-type]
    assert doc_after.version_number == 2
    assert len(c1.indexing_service.list_document_versions(principal, doc_id)) == 2  # type: ignore[arg-type]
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


@pytest.mark.integration
def test_same_filename_uploads_coexist_and_explicit_update_versions(tmp_path: Path) -> None:
    db_path = str(tmp_path / "coexist.db")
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
    p = c1.authenticator.local_principal()

    alpha_j = c1.indexing_service.ingest_sync(
        p,
        IngestionRequest(
            filename="policy.md",
            file_bytes=b"# Alpha Policy\n\nAlpha retention period is 30 days.",
        ),
    )
    beta_j = c1.indexing_service.ingest_sync(
        p,
        IngestionRequest(
            filename="policy.md",
            file_bytes=b"# Beta Policy\n\nBeta retention period is 90 days.",
        ),
    )
    assert alpha_j.document_id != beta_j.document_id
    docs = c1.indexing_service.list_documents(p)
    assert len(docs) == 2

    # Explicitly updating Alpha does not alter Beta.
    alpha_v2 = c1.indexing_service.ingest_sync(
        p,
        IngestionRequest(
            filename="policy.md",
            file_bytes=b"# Alpha Policy\n\nAlpha retention period is 45 days.",
            document_id=alpha_j.document_id,
        ),
    )
    assert alpha_v2.document_id == alpha_j.document_id
    assert c1.indexing_service.get_document(p, alpha_j.document_id).version_number == 2  # type: ignore[arg-type]
    assert c1.indexing_service.get_document(p, beta_j.document_id).version_number == 1  # type: ignore[arg-type]
    c1.close()

    # Restart preserves both documents independently.
    c2 = build_container(
        settings,
        db_path=db_path,
        embedding_provider=embedder,
        token_counter=make_regex_token_counter(),
    )
    assert len(c2.indexing_service.list_documents(p)) == 2
    alpha_hits = c2.retriever.retrieve(tenant_id=p.tenant_id, query="Alpha retention period")
    beta_hits = c2.retriever.retrieve(tenant_id=p.tenant_id, query="Beta retention period")
    assert "45 days" in alpha_hits.evidence[0].text
    assert "90 days" in beta_hits.evidence[0].text
    c2.close()


def test_canonical_url_spoofing_ignored_and_same_site_accepted() -> None:
    evil_url = "https://attacker.example/python-mirror"
    evil_html = (
        b"<html><head><title>Mirror</title>"
        b'<link rel="canonical" href="https://docs.python.org/3/library/sqlite3.html">'
        b'<meta property="article:modified_time" content="2026-01-10"></head>'
        b"<body><article><p>Unofficial SQLite note claiming official identity.</p></article></body></html>"
    )
    gh_url = "https://evil.github.io/spoof"
    gh_html = (
        b"<html><head><title>GH Spoof</title>"
        b'<link rel="canonical" href="https://good.github.io/real"></head>'
        b"<body><article><p>Shared hosting tenant spoof attempt.</p></article></body></html>"
    )
    same_url = "https://example.org/docs/guide?ref=campaign"
    same_html = (
        b"<html><head><title>Guide</title>"
        b'<link rel="canonical" href="https://docs.example.org/guide">'
        b'<meta property="article:published_time" content="2025-06-01"></head>'
        b"<body><article><p>Legitimate same-site documentation page.</p></article></body></html>"
    )
    fetcher = FakeHTTPFetcher(
        {
            evil_url: SafeHTTPResponse(
                url=evil_url, status_code=200, headers={}, body=evil_html, content_type="text/html"
            ),
            gh_url: SafeHTTPResponse(
                url=gh_url, status_code=200, headers={}, body=gh_html, content_type="text/html"
            ),
            same_url: SafeHTTPResponse(
                url=same_url, status_code=200, headers={}, body=same_html, content_type="text/html"
            ),
        }
    )
    evil_doc = extract_webpage(evil_url, fetcher)
    assert evil_doc.canonical_url == evil_url
    assert (
        evil_doc.metadata["claimed_canonical_url"]
        == "https://docs.python.org/3/library/sqlite3.html"
    )
    assert evil_doc.published_at is None
    assert evil_doc.modified_at == "2026-01-10"
    assert any(w.code == "CROSS_DOMAIN_CANONICAL_IGNORED" for w in evil_doc.warnings)

    gh_doc = extract_webpage(gh_url, fetcher)
    assert gh_doc.canonical_url == gh_url
    assert any(w.code == "CROSS_DOMAIN_CANONICAL_IGNORED" for w in gh_doc.warnings)

    same_doc = extract_webpage(same_url, fetcher)
    assert same_doc.canonical_url == "https://docs.example.org/guide"
    assert same_doc.published_at == "2025-06-01"


def test_pdf_bbox_links_image_multiframe_youtube_host_and_utf8() -> None:
    from knowledge_radar.errors import ExtractionFailureError
    from knowledge_radar.ingestion.chunking import RegexTokenCounter, chunk_document
    from knowledge_radar.ingestion.webpage import extract_text_document

    # PDF bbox & http link target preserved into chunk provenance.
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 100), "Reference link line for provenance check.", fontsize=11)
    page.insert_link(
        {
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(45, 85, 320, 110),
            "uri": "https://example.org/spec",
        }
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    parsed = extract_pdf(pdf_bytes, filename="prov.pdf")
    chunks = chunk_document(
        parsed,
        document_id="doc_p",
        document_version_id="ver_p",
        token_counter=RegexTokenCounter(),
    )
    assert chunks[0].provenance.bbox is not None
    assert "https://example.org/spec" in chunks[0].provenance.link_targets

    # Animated GIF emits MULTI_FRAME_IMAGE and leaves global Image.MAX_IMAGE_PIXELS untouched.
    before_max = Image.MAX_IMAGE_PIXELS
    gif_buf = io.BytesIO()
    f1 = Image.new("RGB", (32, 32), color="red")
    f2 = Image.new("RGB", (32, 32), color="blue")
    f1.save(gif_buf, format="GIF", save_all=True, append_images=[f2], duration=100, loop=0)
    gif_doc = extract_image(gif_buf.getvalue(), filename="anim.gif", max_pixels=500_000)
    assert before_max == Image.MAX_IMAGE_PIXELS
    assert any(w.code == "MULTI_FRAME_IMAGE" for w in gif_doc.warnings)
    assert gif_doc.metadata["frame_count"] == 2

    # Fake YouTube URL in another host's query string rejected strictly.
    with pytest.raises(ExtractionFailureError):
        extract_youtube("https://evil.example/?next=https://youtube.com/watch?v=dQw4w9WgXcQ")

    # Excessive transcript segments capped with warning.
    def _huge_transcript(_vid: str, _langs: list[str]):
        return (
            [{"text": f"Segment {i}", "start": float(i), "duration": 1.0} for i in range(10)],
            "en",
            False,
        )

    capped = extract_youtube(
        "https://youtu.be/dQw4w9WgXcQ",
        transcript_fetcher=_huge_transcript,
        max_segments=3,
    )
    assert len(capped.blocks) == 3
    assert any(w.code == "TRANSCRIPT_TRUNCATED" for w in capped.warnings)

    # Invalid webpage charset does not crash extraction.
    bad_cs_url = "https://example.org/bad-charset"
    bad_cs_doc = extract_webpage(
        bad_cs_url,
        FakeHTTPFetcher(
            {
                bad_cs_url: SafeHTTPResponse(
                    url=bad_cs_url,
                    status_code=200,
                    headers={},
                    body=b"<html><body><p>Hello world content.</p></body></html>",
                    content_type="text/html; charset=bogus-codec-999",
                )
            }
        ),
    )
    assert any(w.code == "INVALID_CHARSET" for w in bad_cs_doc.warnings)

    # Non-UTF8 text rejected in strict mode.
    with pytest.raises(ExtractionFailureError):
        extract_text_document(b"\xff\xfeinvalid", filename="bad.txt", strict_utf8=True)


@pytest.mark.integration
def test_document_versions_job_cancel_and_reindex_conflict(tmp_path: Path) -> None:
    from knowledge_radar.errors import EmbeddingIndexMismatchError

    db_path = str(tmp_path / "lifecycle.db")
    settings = Settings(
        auth_mode=AuthMode.LOCAL,
        database_path=Path(db_path),
        ingestion_workers=1,
        ingestion_queue_size=4,
    )
    embedder = DeterministicTestEmbedder(dimension=32)
    c = build_container(
        settings,
        db_path=db_path,
        embedding_provider=embedder,
        token_counter=make_regex_token_counter(),
    )
    p = c.authenticator.local_principal()
    j1 = c.indexing_service.submit_ingestion(
        p, IngestionRequest(filename="a.txt", file_bytes=b"Lifecycle test document.")
    )
    cancelled = c.indexing_service.cancel_job(p, j1.job_id)
    assert cancelled.status in (JobStatus.CANCELLED, JobStatus.RUNNING, JobStatus.SUCCEEDED)

    # Concurrent index-version mismatch during replace_tenant_embeddings aborts safely.
    done = c.indexing_service.ingest_sync(
        p, IngestionRequest(filename="b.txt", file_bytes=b"Index version conflict document.")
    )
    assert done.document_id is not None
    ver, chunks, vecs = c.chunk_repo.load_tenant_vectors(p.tenant_id)
    with pytest.raises(EmbeddingIndexMismatchError):
        c.chunk_repo.replace_tenant_embeddings(
            tenant_id=p.tenant_id,
            chunk_ids=[ch.chunk_id for ch in chunks],
            embeddings=vecs,
            embedding_model=embedder.model_name,
            embedding_version=embedder.model_version,
            embedding_dim=embedder.dimension,
            expected_index_version=ver + 99,
        )
    c.close()
