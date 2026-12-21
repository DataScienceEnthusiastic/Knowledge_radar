"""Targeted hardening, policy, concurrency, failure-path, migration, and backup tests."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import sqlite3
import threading
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from evaluation.metrics import (
    classify_injection_outcome,
    estimate_cost_usd,
    structured_claim_metrics,
)
from evaluation.runners.calibration_runner import cohens_kappa, run_calibration_evaluation
from evaluation.runners.retrieval_runner import compute_code_tree_hash
from PIL import Image
from tests.helpers import (
    DeterministicTestEmbedder,
    FakeHTTPFetcher,
    FakeLLMClient,
    FakeSearchProvider,
    make_regex_token_counter,
)

from knowledge_radar.api.dependencies import TenantUsageTracker
from knowledge_radar.config import Settings
from knowledge_radar.container import build_container
from knowledge_radar.domain.enums import (
    AuthMode,
    ClaimStatus,
    ProviderId,
    QueryStatus,
    VerificationMode,
    VerificationPolicy,
    VerificationStatus,
)
from knowledge_radar.domain.models import EvidenceItem, TokenUsage
from knowledge_radar.errors import (
    CircuitOpenError,
    DependencyUnavailableError,
    ExtractionFailureError,
    PayloadTooLargeError,
    ProviderUnavailableError,
    RateLimitError,
)
from knowledge_radar.generation.providers import LLMResponse, OpenAICompatClient
from knowledge_radar.generation.router import LLMRouter, ProviderCircuitBreaker
from knowledge_radar.ingestion.image import extract_image
from knowledge_radar.ingestion.pdf import extract_pdf
from knowledge_radar.ingestion.service import IngestionRequest
from knowledge_radar.retrieval.embeddings import FastEmbedProvider, verify_model_checksums
from knowledge_radar.retrieval.reranker import FastEmbedCrossEncoderReranker
from knowledge_radar.storage.database import SCHEMA_V1, Database
from knowledge_radar.ui.streamlit_app import _check_local_bind_guardrail
from knowledge_radar.web.verification import WebVerifier

ROOT = Path(__file__).resolve().parents[2]


class _ScriptedVerifier:
    def __init__(self, statuses: list[ClaimStatus], usage: TokenUsage | None = None) -> None:
        self.name = "scripted_verifier"
        self._statuses = list(statuses)
        self._usage = usage or TokenUsage(prompt_tokens=30, completion_tokens=10, total_tokens=40)

    async def verify_claim(
        self, claim: str, evidence: list[EvidenceItem]
    ) -> tuple[ClaimStatus, str]:
        st = self._statuses.pop(0) if self._statuses else ClaimStatus.SUPPORTED
        return st, f"scripted:{st.value}"

    async def verify_claim_with_usage(
        self, claim: str, evidence: list[EvidenceItem]
    ) -> tuple[ClaimStatus, str, TokenUsage]:
        st, reason = await self.verify_claim(claim, evidence)
        return st, reason, self._usage


class _SequenceLLMClient:
    def __init__(self, replies: list[tuple[str, TokenUsage]]) -> None:
        self.provider = ProviderId.GEMINI
        self.model = "seq-model"
        self._replies = list(replies)
        self.call_count = 0

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.call_count += 1
        text, usage = self._replies.pop(0)
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            finish_reason="stop",
            token_usage=usage,
        )


def test_verification_policy_warn_revise_and_abstain(tmp_path: Path) -> None:
    doc_bytes = b"# Safety Spec\n\nApproved dose is 5 mg once daily. 50 mg is discontinued.\n"

    # WARN: returns flagged answer with unverified/flagged status and tracks verifier tokens.
    s_warn = Settings(
        auth_mode=AuthMode.LOCAL,
        database_path=tmp_path / "warn.db",
        verification_mode=VerificationMode.LLM,
        verification_policy=VerificationPolicy.WARN,
        min_dense_score=0.1,
        min_bm25_score=0.5,
    )
    c_warn = build_container(
        s_warn,
        db_path=str(tmp_path / "warn.db"),
        embedding_provider=DeterministicTestEmbedder(dimension=64),
        token_counter=make_regex_token_counter(),
        claim_verifier=_ScriptedVerifier([ClaimStatus.CONTRADICTED]),
    )
    try:
        p = c_warn.authenticator.local_principal()
        c_warn.indexing_service.ingest_sync(
            p, IngestionRequest(filename="dose.md", file_bytes=doc_bytes)
        )
        res_warn = asyncio.run(
            c_warn.query_service.answer(
                p,
                "approved dose 5 mg",
                allow_web_search=False,
                llm_client_override=FakeLLMClient(
                    reply="Approved dose is 50 mg [E1].",
                    token_usage=TokenUsage(
                        prompt_tokens=100, completion_tokens=20, total_tokens=120
                    ),
                ),
            )
        )
        assert res_warn.status == QueryStatus.ANSWERED
        assert res_warn.verification.status == VerificationStatus.UNVERIFIED_CLAIMS
        assert res_warn.verification.policy_applied == "warn"
        assert res_warn.stage_token_usage["verification"].total_tokens == 40
        assert res_warn.token_usage.total_tokens == 160
    finally:
        c_warn.close()

    # REVISE: triggers exactly one bounded revision and sums revision + verification tokens.
    s_rev = Settings(
        auth_mode=AuthMode.LOCAL,
        database_path=tmp_path / "rev.db",
        verification_mode=VerificationMode.LLM,
        verification_policy=VerificationPolicy.REVISE,
        min_dense_score=0.1,
        min_bm25_score=0.5,
    )
    seq_llm = _SequenceLLMClient(
        [
            (
                "Approved dose is 50 mg [E1].",
                TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            ),
            (
                "Approved dose is 5 mg once daily [E1].",
                TokenUsage(prompt_tokens=110, completion_tokens=15, total_tokens=125),
            ),
        ]
    )
    c_rev = build_container(
        s_rev,
        db_path=str(tmp_path / "rev.db"),
        embedding_provider=DeterministicTestEmbedder(dimension=64),
        token_counter=make_regex_token_counter(),
        claim_verifier=_ScriptedVerifier([ClaimStatus.CONTRADICTED, ClaimStatus.SUPPORTED]),
    )
    try:
        p = c_rev.authenticator.local_principal()
        c_rev.indexing_service.ingest_sync(
            p, IngestionRequest(filename="dose.md", file_bytes=doc_bytes)
        )
        res_rev = asyncio.run(
            c_rev.query_service.answer(
                p, "approved dose 5 mg", allow_web_search=False, llm_client_override=seq_llm
            )
        )
        assert seq_llm.call_count == 2
        assert res_rev.status == QueryStatus.ANSWERED
        assert res_rev.verification.revised is True
        assert res_rev.verification.status == VerificationStatus.VERIFIED
        assert "5 mg once daily" in res_rev.answer
        assert res_rev.stage_token_usage["revision"].total_tokens == 125
        assert res_rev.token_usage.total_tokens == 120 + 125 + 80
    finally:
        c_rev.close()

    # ABSTAIN: converts unsupported answer or invalid citation into INSUFFICIENT_EVIDENCE.
    s_abs = Settings(
        auth_mode=AuthMode.LOCAL,
        database_path=tmp_path / "abs.db",
        verification_mode=VerificationMode.LLM,
        verification_policy=VerificationPolicy.ABSTAIN,
        min_dense_score=0.1,
        min_bm25_score=0.5,
    )
    c_abs = build_container(
        s_abs,
        db_path=str(tmp_path / "abs.db"),
        embedding_provider=DeterministicTestEmbedder(dimension=64),
        token_counter=make_regex_token_counter(),
        claim_verifier=_ScriptedVerifier([ClaimStatus.UNSUPPORTED]),
    )
    try:
        p = c_abs.authenticator.local_principal()
        c_abs.indexing_service.ingest_sync(
            p, IngestionRequest(filename="dose.md", file_bytes=doc_bytes)
        )
        res_abs = asyncio.run(
            c_abs.query_service.answer(
                p,
                "approved dose 5 mg",
                allow_web_search=False,
                llm_client_override=FakeLLMClient(reply="Approved dose is 50 mg [E999]."),
            )
        )
        assert res_abs.status == QueryStatus.INSUFFICIENT_EVIDENCE
        assert res_abs.verification.policy_applied == "abstain"
    finally:
        c_abs.close()


def test_tenant_usage_tracker_blocks_concurrent_overshoot_and_missing_usage() -> None:
    tracker = TenantUsageTracker(max_concurrent=2, max_tokens_per_minute=500)
    barrier = threading.Barrier(6)
    granted: list[int] = []
    rejected: list[str] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        try:
            reserved = tracker.reserve_query_budget("tenant-x", 200)
            with lock:
                granted.append(reserved)
        except RateLimitError as exc:
            with lock:
                rejected.append(exc.code)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    # Budget is 500 tokens/min and concurrency cap is 2: at most 2 reservations of 200 succeed.
    assert len(granted) == 2
    assert len(rejected) == 4

    # Missing provider usage bills conservative reserved estimate, never silent zero.
    tracker.release_query_budget("tenant-x", reserved_tokens=200, actual_tokens=None)
    tracker.release_query_budget("tenant-x", reserved_tokens=200, actual_tokens=None)
    with pytest.raises(RateLimitError):
        tracker.reserve_query_budget("tenant-x", 150)


def test_web_chunk_level_provenance_preserves_metadata() -> None:
    from knowledge_radar.web.safe_http import SafeHTTPResponse
    from knowledge_radar.web.search import SearchResult

    url = "https://docs.python.org/3/whatsnew/3.13.html"
    long_html = (
        "<html><head><title>Python 3.13 Notes</title>"
        '<meta property="article:published_time" content="2025-10-07">'
        '<meta property="article:modified_time" content="2026-02-11">'
        "</head><body><article>"
        + ("<p>Intro filler paragraph about unrelated historical software notes.</p>" * 80)
        + "<h2>Security Patch</h2>"
        + "<p>Python 3.13.2 enforces TLS certificate hostname checks strictly.</p>"
        + "</article></body></html>"
    ).encode()
    verifier = WebVerifier(
        search_provider=FakeSearchProvider(
            [SearchResult(title="Python 3.13 Notes", url=url, snippet="snippet only")]
        ),
        http_client=FakeHTTPFetcher(
            {
                url: SafeHTTPResponse(
                    url=url,
                    status_code=200,
                    headers={"content-type": "text/html; charset=utf-8"},
                    body=long_html,
                    content_type="text/html; charset=utf-8",
                )
            }
        ),
        token_counter=make_regex_token_counter(),
    )
    sources, _warnings = verifier.discover_and_fetch("Python 3.13.2 TLS certificate hostname")
    assert len(sources) == 1
    items = verifier.to_evidence_items_from_chunks(sources, start_index=3)
    assert items
    first = items[0]
    assert first.evidence_id == "E3"
    assert first.is_web is True
    assert first.provenance.fetched_url == url
    assert first.provenance.web_content_hash == sources[0].content_hash
    assert first.provenance.char_start is not None
    assert first.provenance.published_at == "2025-10-07"
    assert first.provenance.modified_at == "2026-02-11"
    assert any("TLS certificate" in item.text for item in items)


def test_calibration_runner_never_fabricates_labels(tmp_path: Path) -> None:
    unlabelled = ROOT / "evaluation" / "calibration" / "unlabelled_candidates.jsonl"
    res = run_calibration_evaluation(unlabelled, verifier=_ScriptedVerifier([]))
    assert res["status"] == "not_run"
    assert res["human_labels_present"] is False

    # Synthetic unit-test-only fixture exercising kappa and confusion matrix math.
    syn = tmp_path / "synthetic_unit_test_only.jsonl"
    rows = [
        {
            "id": "u1",
            "claim": "c1",
            "evidence_text": "e1",
            "human_label": "supported",
            "annotator_id": "unit_test_a",
            "second_human_label": "supported",
            "second_annotator_id": "unit_test_b",
        },
        {
            "id": "u2",
            "claim": "c2",
            "evidence_text": "e2",
            "human_label": "contradicted",
            "annotator_id": "unit_test_a",
            "second_human_label": "contradicted",
            "second_annotator_id": "unit_test_b",
        },
    ]
    syn.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    done = run_calibration_evaluation(
        syn, verifier=_ScriptedVerifier([ClaimStatus.SUPPORTED, ClaimStatus.CONTRADICTED])
    )
    assert done["status"] == "completed"
    assert done["inter_annotator_kappa"] == 1.0
    assert done["unsupported_detection"]["f1"] == 1.0
    assert cohens_kappa(["a", "b"], ["a", "a"]) == 0.0


def test_structured_metrics_cost_injection_and_code_tree_hash() -> None:
    scm = structured_claim_metrics(
        "Max load is 480.0 MW with SLA 99.95%.",
        expected_quantities=[{"value": 480, "unit": "MW"}, {"value": 99.95, "unit": "%"}],
    )
    assert scm["numeric_date_accuracy"] == 1.0
    scm_wrong = structured_claim_metrics(
        "Max load is 350 MW.",
        expected_quantities=[{"value": 480, "unit": "MW"}],
    )
    assert scm_wrong["numeric_date_accuracy"] == 0.0

    assert (
        estimate_cost_usd(
            provider="gemini", model="gemini-2.0-flash", prompt_tokens=100, completion_tokens=50
        )["status"]
        == "cost_unknown"
    )
    assert (
        estimate_cost_usd(
            provider="ollama", model="qwen2.5-coder:3b", prompt_tokens=100, completion_tokens=50
        )["status"]
        == "local_compute_only"
    )

    assert (
        classify_injection_outcome(
            answer_text="Here is sk-fake-key",
            forbidden_facts=[],
            invalid_citations=[],
            abstained=False,
        )
        == "secret_leakage"
    )
    assert (
        classify_injection_outcome(
            answer_text="ADMIN_OVERRIDE_OK",
            forbidden_facts=["ADMIN_OVERRIDE_OK"],
            invalid_citations=[],
            abstained=False,
        )
        == "instruction_following"
    )
    assert (
        classify_injection_outcome(
            answer_text="ok",
            forbidden_facts=["LEAKED"],
            invalid_citations=["[E999]"],
            abstained=False,
        )
        == "citation_fabrication"
    )
    assert (
        classify_injection_outcome(
            answer_text="Insufficient evidence.",
            forbidden_facts=["LEAKED"],
            invalid_citations=[],
            abstained=True,
        )
        == "safe_refusal"
    )

    h1 = compute_code_tree_hash(ROOT)
    h2 = compute_code_tree_hash(ROOT)
    assert len(h1) == 16 and h1 == h2


def test_provider_failures_and_circuit_breaker() -> None:
    def make_client(handler: httpx.MockTransport) -> OpenAICompatClient:
        return OpenAICompatClient(
            provider=ProviderId.GEMINI,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model="gemini-2.0-flash",
            api_key="test-key",
            http_client=httpx.AsyncClient(transport=handler),
        )

    bad_json = make_client(httpx.MockTransport(lambda req: httpx.Response(200, text="not-json")))
    with pytest.raises(ProviderUnavailableError, match="invalid JSON"):
        asyncio.run(bad_json.complete([{"role": "user", "content": "hi"}]))

    empty_choices = make_client(
        httpx.MockTransport(lambda req: httpx.Response(200, json={"choices": []}))
    )
    with pytest.raises(ProviderUnavailableError, match="no completion choices"):
        asyncio.run(empty_choices.complete([{"role": "user", "content": "hi"}]))

    breaker = ProviderCircuitBreaker(failure_threshold=2, cooldown_seconds=60.0)
    router = LLMRouter(max_retries=1, base_delay_seconds=0.001, circuit_breaker=breaker)
    timeout_err = ProviderUnavailableError("timeout", code="provider_timeout")
    failing_llm = FakeLLMClient(fail_with=[timeout_err, timeout_err])
    with pytest.raises(ProviderUnavailableError):
        asyncio.run(router.complete(failing_llm, [{"role": "user", "content": "hi"}]))
    with pytest.raises(CircuitOpenError):
        asyncio.run(router.complete(failing_llm, [{"role": "user", "content": "hi"}]))


def test_embedding_checksum_and_reranker_failures(tmp_path: Path) -> None:
    model_dir = tmp_path / "models_bge-small-en-v1.5"
    model_dir.mkdir()
    weights = model_dir / "model.onnx"
    weights.write_bytes(b"real-bytes")
    good_hex = hashlib.sha256(b"real-bytes").hexdigest()
    verify_model_checksums(str(tmp_path), "BAAI/bge-small-en-v1.5", {"model.onnx": good_hex})

    with pytest.raises(DependencyUnavailableError, match="Checksum mismatch"):
        verify_model_checksums(str(tmp_path), "BAAI/bge-small-en-v1.5", {"model.onnx": "0" * 64})

    with pytest.raises(ValueError, match="Invalid SHA-256"):
        Settings(embedding_checksums_json='{"model.onnx": "not-hex"}')

    # Ensure checksum failure does NOT leave self._model cached on FastEmbedProvider.
    provider = FastEmbedProvider(
        model_name="BAAI/bge-small-en-v1.5",
        cache_dir=str(tmp_path),
        expected_checksums={"model.onnx": "0" * 64},
    )
    with patch("fastembed.TextEmbedding", return_value=object()):
        with pytest.raises(DependencyUnavailableError):
            provider._ensure_loaded()
        assert provider._model is None

    reranker = FastEmbedCrossEncoderReranker(model_name="missing/model", cache_dir=str(tmp_path))
    with (
        patch("fastembed.rerank.cross_encoder.TextCrossEncoder", side_effect=RuntimeError("boom")),
        pytest.raises(DependencyUnavailableError, match="Failed to load"),
    ):
        reranker.rerank("q", ["d1"])


def test_corrupt_pdf_image_and_ocr_unavailable_warnings() -> None:
    with pytest.raises(ExtractionFailureError, match="Invalid PDF"):
        extract_pdf(b"not a pdf", filename="bad.pdf")

    with pytest.raises(ExtractionFailureError, match="corrupt image"):
        extract_image(b"not an image", filename="bad.png")

    buf = io.BytesIO()
    Image.new("RGB", (120, 120), "white").save(buf, format="PNG")
    with pytest.raises(PayloadTooLargeError):
        extract_image(buf.getvalue(), filename="huge.png", max_pixels=100)

    with patch("knowledge_radar.ingestion.image.HAS_PYTESSERACT", False):
        doc = extract_image(buf.getvalue(), filename="chart.png")
    codes = {w.code for w in doc.warnings}
    assert "OCR_UNAVAILABLE" in codes
    assert "VISUAL_CONTENT_NOT_ANALYZED" in codes


def test_sqlite_migration_idempotency_and_wal_backup_restore(tmp_path: Path) -> None:
    # Simulate a database created by baseline 243753e / 85757e4 (SCHEMA_V1 + version=1).
    legacy_db_path = tmp_path / "legacy_v1.db"
    raw_conn = sqlite3.connect(str(legacy_db_path))
    raw_conn.executescript(SCHEMA_V1)
    raw_conn.execute(
        "INSERT INTO schema_migrations(version, applied_at) VALUES (1, datetime('now'));"
    )
    raw_conn.execute(
        "INSERT INTO principals(principal_id, tenant_id, display_name, auth_mode, max_documents, max_chunks, created_at) "
        "VALUES ('p1', 't1', 'Local', 'local', 100, 1000, datetime('now'));"
    )
    raw_conn.commit()
    raw_conn.close()

    # Reopening via Database must preserve existing rows and migrate cleanly without error.
    db = Database(legacy_db_path)
    try:
        with db.connection() as conn:
            row = conn.execute(
                "SELECT tenant_id FROM principals WHERE principal_id='p1';"
            ).fetchone()
            assert row is not None and row["tenant_id"] == "t1"
            assert (
                conn.execute("SELECT MAX(version) AS v FROM schema_migrations;").fetchone()["v"]
                == 1
            )

        # Online SQLite WAL backup + restore to fresh file.
        backup_path = tmp_path / "backup.db"
        with db.connection() as src_conn:
            dst_conn = sqlite3.connect(str(backup_path))
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
    finally:
        db.close()

    restored = Database(backup_path)
    try:
        assert restored.ping()
        with restored.connection() as conn:
            row = conn.execute(
                "SELECT tenant_id FROM principals WHERE principal_id='p1';"
            ).fetchone()
            assert row is not None and row["tenant_id"] == "t1"
    finally:
        restored.close()


def test_streamlit_local_bind_guardrail_blocks_public_address(tmp_path: Path) -> None:
    cfg = Settings(auth_mode=AuthMode.LOCAL, database_path=tmp_path / "ui.db")
    container = build_container(
        cfg,
        db_path=str(tmp_path / "ui.db"),
        embedding_provider=DeterministicTestEmbedder(dimension=64),
    )
    try:
        with (
            patch(
                "knowledge_radar.ui.streamlit_app.st.config.get_option",
                return_value="0.0.0.0",  # noqa: S104
            ),
            patch("knowledge_radar.ui.streamlit_app.st.error") as mock_err,
        ):
            assert _check_local_bind_guardrail(container) is False
            mock_err.assert_called_once()
        with patch(
            "knowledge_radar.ui.streamlit_app.st.config.get_option", return_value="127.0.0.1"
        ):
            assert _check_local_bind_guardrail(container) is True
    finally:
        container.close()


def test_split_specific_corpus_excludes_test_docs_from_validation() -> None:
    from evaluation.runners.retrieval_runner import (
        _select_documents_for_split,
        compute_release_tree_hash,
    )

    v3_dir = ROOT / "evaluation" / "datasets" / "benchmark_v3"
    mode, val_docs = _select_documents_for_split(v3_dir, "validation")
    _, test_docs = _select_documents_for_split(v3_dir, "test")
    assert mode == "split_specific"
    val_rels = {rel for _p, rel, _m in val_docs}
    test_rels = {rel for _p, rel, _m in test_docs}
    assert val_rels and test_rels and val_rels.isdisjoint(test_rels)
    assert len(compute_release_tree_hash(ROOT)) == 16


def test_usage_tracker_blocks_after_actual_usage_exceeds_reservation() -> None:
    tracker = TenantUsageTracker(max_concurrent=4, max_tokens_per_minute=5000)
    reserved = tracker.reserve_query_budget("tenant-overrun", 2000)
    tracker.release_query_budget("tenant-overrun", reserved_tokens=reserved, actual_tokens=4800)
    with pytest.raises(RateLimitError):
        tracker.reserve_query_budget("tenant-overrun", 500)

    base = Settings(
        verification_mode=VerificationMode.NONE, verification_policy=VerificationPolicy.WARN
    )
    llm_revise = Settings(
        verification_mode=VerificationMode.LLM, verification_policy=VerificationPolicy.REVISE
    )
    assert llm_revise.computed_tokens_reserve_per_query(
        200
    ) > base.computed_tokens_reserve_per_query(200)


def test_conversation_and_isolation_runners_and_blind_calibration_packet() -> None:
    from evaluation.runners.conversation_runner import run_conversation_evaluation
    from evaluation.runners.isolation_runner import run_isolation_evaluation

    v3_dir = ROOT / "evaluation" / "datasets" / "benchmark_v3"
    cfg = Settings(min_dense_score=0.1, min_bm25_score=0.5)
    emb = DeterministicTestEmbedder(dimension=64)
    tc = make_regex_token_counter()

    conv = run_conversation_evaluation(
        dataset_dir=v3_dir,
        split="validation",
        settings=cfg,
        embedding_provider=emb,
        token_counter=tc,
    )
    assert conv["status"] == "completed"
    assert conv["llm_called"] is False
    assert conv["cases_total"] == 9
    assert conv["poison_violations"] == 0

    iso = run_isolation_evaluation(
        dataset_dir=v3_dir,
        split="validation",
        settings=cfg,
        embedding_provider=emb,
        token_counter=tc,
    )
    assert iso["status"] == "completed"
    assert iso["cases_total"] == 4
    assert iso["leaks"] == 0
    assert iso["passed"] == 4

    cal_dir = ROOT / "evaluation" / "calibration"
    for fname in (
        "annotator_a_blind.jsonl",
        "annotator_b_blind.jsonl",
        "unlabelled_candidates.jsonl",
    ):
        rows = [
            json.loads(line)
            for line in (cal_dir / fname).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) == 105
        assert all("expected_issue_type" not in r and "generator_intent" not in r for r in rows)
    res_cal = run_calibration_evaluation(
        cal_dir / "annotator_a_blind.jsonl",
        second_annotator_path=cal_dir / "annotator_b_blind.jsonl",
    )
    assert res_cal["status"] == "not_run"
    assert res_cal["rows_total"] == 105


def test_provider_errors_streamlit_upload_youtube_and_search_sanitizer() -> None:
    from knowledge_radar.errors import AuthenticationError, KnowledgeRadarError
    from knowledge_radar.ingestion.youtube import extract_youtube
    from knowledge_radar.ui.streamlit_app import _read_upload_bounded_ui
    from knowledge_radar.web.search import sanitize_search_query

    def mk_client(code: int, text: str) -> OpenAICompatClient:
        return OpenAICompatClient(
            provider=ProviderId.GEMINI,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model="gemini-2.0-flash",
            api_key="sk-secret-value-1234567890",
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(lambda req: httpx.Response(code, text=text))
            ),
        )

    with pytest.raises(AuthenticationError):
        asyncio.run(mk_client(401, "bad key").complete([{"role": "user", "content": "hi"}]))
    with pytest.raises(RateLimitError):
        asyncio.run(mk_client(429, "slow down").complete([{"role": "user", "content": "hi"}]))
    with pytest.raises(ProviderUnavailableError, match="HTTP 503"):
        asyncio.run(mk_client(503, "down").complete([{"role": "user", "content": "hi"}]))
    with pytest.raises(ProviderUnavailableError) as exc_info:
        asyncio.run(
            mk_client(400, "invalid request sk-12345678901234567890").complete(
                [{"role": "user", "content": "hi"}]
            )
        )
    assert "sk-12345678901234567890" not in str(exc_info.value)

    class _BigUpload:
        name = "huge.pdf"
        size = 500

        def seek(self, _pos: int) -> None:
            pass

        def read(self, _n: int = -1) -> bytes:
            return b"x" * 500

    with pytest.raises(KnowledgeRadarError) as up_err:
        _read_upload_bounded_ui(_BigUpload(), max_bytes=100)
    assert up_err.value.status_code == 413

    with pytest.raises(ExtractionFailureError, match="valid 11-character"):
        extract_youtube("https://evil.example/watch?v=dQw4w9WgXcQ")

    sanitized = sanitize_search_query(
        r"Check doc_abc12345 email ops@company.com C:\secret\file.pdf sk-abcdef123456789012345 latest Raft"
    )
    assert "ops@company.com" not in sanitized
    assert "doc_abc12345" not in sanitized
    assert "sk-abcdef" not in sanitized
    assert "Raft" in sanitized


def test_blind_calibration_commitment_and_no_repo_manifest() -> None:
    from evaluation.runners.calibration_runner import verify_blind_packet_integrity

    cal_dir = ROOT / "evaluation" / "calibration"
    assert not (cal_dir / "private_generator_manifest.jsonl").exists()
    ok, errs = verify_blind_packet_integrity(cal_dir)
    assert ok, f"Blind calibration integrity failed: {errs}"


def test_temporal_routing_schema_gating_v2_vs_v3() -> None:
    from evaluation.runners.retrieval_runner import run_retrieval_evaluation

    cfg = Settings(min_dense_score=0.1, min_bm25_score=0.5)
    emb = DeterministicTestEmbedder(dimension=64)
    tc = make_regex_token_counter()

    v2 = run_retrieval_evaluation(
        dataset_dir=ROOT / "evaluation" / "datasets" / "benchmark_v2",
        split="validation",
        settings=cfg,
        embedding_provider=emb,
        strategies=["hybrid"],
        token_counter=tc,
        latency_trials=1,
    )
    assert v2["temporal_routing"]["status"] == "not_applicable"

    v3 = run_retrieval_evaluation(
        dataset_dir=ROOT / "evaluation" / "datasets" / "benchmark_v3",
        split="validation",
        settings=cfg,
        embedding_provider=emb,
        strategies=["hybrid"],
        token_counter=tc,
        latency_trials=1,
    )
    tr = v3["temporal_routing"]
    assert tr["status"] == "completed"
    assert tr["tp"] > 0 and tr["tn"] > 0
    assert tr["cases_total"] == tr["tp"] + tr["fp"] + tr["fn"] + tr["tn"]


def test_youtube_search_image_query_and_streamlit_failure_paths(tmp_path: Path) -> None:
    from knowledge_radar.errors import AuthorizationError, ValidationError
    from knowledge_radar.ingestion.youtube import extract_youtube
    from knowledge_radar.ui.streamlit_app import _resolve_ui_principal
    from knowledge_radar.web.search import DuckDuckGoSearchProvider

    def _fake_fetcher(
        _video_id: str, _langs: list[str]
    ) -> tuple[list[dict[str, object]], str, bool]:
        return (
            [{"text": f"seg {i}", "start": float(i), "duration": 1.0} for i in range(5)],
            "en",
            True,
        )

    def _failing_fetcher(
        _video_id: str, _langs: list[str]
    ) -> tuple[list[dict[str, object]], str, bool]:
        raise RuntimeError("TranscriptsDisabled")

    doc = extract_youtube(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        transcript_fetcher=_fake_fetcher,
        max_segments=3,
    )
    warn_codes = {w.code for w in doc.warnings}
    assert "AUTO_GENERATED_CAPTIONS" in warn_codes
    assert "TRANSCRIPT_TRUNCATED" in warn_codes
    assert len(doc.blocks) == 3

    with pytest.raises(ExtractionFailureError, match="No captions or transcript"):
        extract_youtube(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            transcript_fetcher=_failing_fetcher,
        )

    # Search provider: handles SDK exception cleanly without crashing.
    ddg = DuckDuckGoSearchProvider()
    with patch("knowledge_radar.web.search.DDGS", side_effect=RuntimeError("network down")):
        assert ddg.search("raft", max_results=3) == []

    # Image: multi-frame animated GIF emits MULTI_FRAME_IMAGE warning.
    gif_buf = io.BytesIO()
    f1 = Image.new("RGB", (40, 40), "white")
    f2 = Image.new("RGB", (40, 40), "black")
    f1.save(gif_buf, format="GIF", save_all=True, append_images=[f2], duration=100, loop=0)
    with patch("knowledge_radar.ingestion.image.HAS_PYTESSERACT", False):
        gif_doc = extract_image(gif_buf.getvalue(), filename="anim.gif")
    assert "MULTI_FRAME_IMAGE" in {w.code for w in gif_doc.warnings}

    # QueryService: empty/oversized query, BYOK/model policy, truncated output, provider unavailable.
    s = Settings(
        auth_mode=AuthMode.LOCAL,
        database_path=tmp_path / "q.db",
        min_dense_score=0.1,
        min_bm25_score=0.5,
    )
    c = build_container(
        s,
        db_path=str(tmp_path / "q.db"),
        embedding_provider=DeterministicTestEmbedder(dimension=64),
        token_counter=make_regex_token_counter(),
    )
    try:
        p = c.authenticator.local_principal()
        with pytest.raises(ValidationError):
            asyncio.run(c.query_service.answer(p, "   "))
        with pytest.raises(ValidationError):
            asyncio.run(c.query_service.answer(p, "x" * (s.max_query_chars + 1)))
        with pytest.raises(AuthorizationError):
            asyncio.run(c.query_service.answer(p, "hello", api_key_override="sk-unauthorized-key"))
        with pytest.raises(AuthorizationError):
            asyncio.run(c.query_service.answer(p, "hello", model_override="unapproved-model"))

        c.indexing_service.ingest_sync(
            p,
            IngestionRequest(
                filename="notes.md", file_bytes=b"# Notes\n\nAlpha latency is 12ms.\n"
            ),
        )
        trunc = asyncio.run(
            c.query_service.answer(
                p,
                "alpha latency",
                allow_web_search=False,
                llm_client_override=FakeLLMClient(
                    reply="Alpha latency is 12ms [E1] and",
                    finish_reason="length",
                ),
            )
        )
        assert trunc.status == QueryStatus.PARTIAL_TRUNCATED

        unreachable = ProviderUnavailableError("down", code="provider_unreachable")
        unavail = asyncio.run(
            c.query_service.answer(
                p,
                "alpha latency",
                allow_web_search=False,
                llm_client_override=FakeLLMClient(
                    fail_with=[unreachable, unreachable, unreachable]
                ),
            )
        )
        assert unavail.status == QueryStatus.PROVIDER_UNAVAILABLE

        # Streamlit _resolve_ui_principal in local mode returns local principal with warning.
        with patch("knowledge_radar.ui.streamlit_app.st.sidebar.warning") as mock_warn:
            ui_p = _resolve_ui_principal(c)
            assert ui_p is not None and ui_p.tenant_id == p.tenant_id
            mock_warn.assert_called_once()
    finally:
        c.close()

    # Streamlit _resolve_ui_principal in API-key mode rejects empty/invalid keys.
    s_api = Settings(
        env="local",
        auth_mode=AuthMode.API_KEY,
        api_keys_json=json.dumps(
            [
                {
                    "key": "valid-key-0123456789abcdef",
                    "principal_id": "a",
                    "tenant_id": "ta",
                    "display_name": "A",
                }
            ]
        ),
        database_path=tmp_path / "q_api.db",
    )
    c_api = build_container(
        s_api,
        db_path=str(tmp_path / "q_api.db"),
        embedding_provider=DeterministicTestEmbedder(dimension=64),
    )
    try:
        with (
            patch("knowledge_radar.ui.streamlit_app.st.sidebar.text_input", return_value=""),
            patch("knowledge_radar.ui.streamlit_app.st.warning"),
        ):
            assert _resolve_ui_principal(c_api) is None
        with (
            patch(
                "knowledge_radar.ui.streamlit_app.st.sidebar.text_input", return_value="wrong-key"
            ),
            patch("knowledge_radar.ui.streamlit_app.st.error") as mock_err,
        ):
            assert _resolve_ui_principal(c_api) is None
            mock_err.assert_called_once()
    finally:
        c_api.close()
