"""Web verification and temporal-intent evaluation runner (no oracle snapshot IDs)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evaluation.metrics import binary_classification_metrics
from knowledge_radar.domain.enums import SourceAuthority
from knowledge_radar.web.safe_http import SafeHTTPResponse
from knowledge_radar.web.search import SearchResult
from knowledge_radar.web.verification import (
    WebVerifier,
    classify_temporal_intent,
    compare_claim_texts,
)


class _FixtureSearchProvider:
    """Mocks the network search boundary without receiving ground-truth snapshot IDs."""

    name = "fixture_search"

    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self._pages = pages

    def search(self, query: str, *, max_results: int = 3) -> list[SearchResult]:
        q_terms = {t for t in query.lower().split() if len(t) > 2}
        scored: list[tuple[int, dict[str, Any]]] = []
        for page in self._pages:
            haystack = f"{page.get('title', '')} {page.get('body', '')}".lower()
            hits = sum(1 for t in q_terms if t in haystack)
            if hits > 0:
                scored.append((hits, page))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            SearchResult(title=p["title"], url=p["url"], snippet=p.get("snippet", ""))
            for _s, p in scored[:max_results]
        ]


class _FixtureHTTPFetcher:
    """Serves HTML fixture bodies by URL at the HTTP boundary."""

    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self._by_url = {p["url"]: p for p in pages}

    def get(self, url: str, *, headers: dict[str, str] | None = None) -> SafeHTTPResponse:
        page = self._by_url.get(url)
        if page is None:
            return SafeHTTPResponse(
                url=url,
                status_code=404,
                headers={},
                body=b"Not Found",
                content_type="text/html",
            )
        pub_meta = (
            f'<meta property="article:published_time" content="{page["published_at"]}">'
            if page.get("published_at")
            else ""
        )
        mod_meta = (
            f'<meta property="article:modified_time" content="{page["modified_at"]}">'
            if page.get("modified_at")
            else ""
        )
        canon_meta = (
            f'<link rel="canonical" href="{page["canonical_claim"]}">'
            if page.get("canonical_claim")
            else ""
        )
        html = (
            f"<html><head><title>{page['title']}</title>{pub_meta}{mod_meta}{canon_meta}</head>"
            f"<body><article><p>{page['body']}</p></article></body></html>"
        ).encode()
        return SafeHTTPResponse(
            url=url,
            status_code=200,
            headers={"content-type": "text/html; charset=utf-8"},
            body=html,
            content_type="text/html; charset=utf-8",
        )


def run_web_evaluation(dataset_dir: Path, *, reference_year: int = 2026) -> dict[str, Any]:
    fixture_path = dataset_dir / "web_fixtures.json"
    if not fixture_path.is_file():
        return {"status": "not_run", "reason": "No web_fixtures.json in dataset."}
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    pages = fixture.get("pages", [])
    temporal_cases = fixture.get("temporal_cases", [])
    conflict_cases = fixture.get("conflict_cases", [])

    search_provider = _FixtureSearchProvider(pages)
    http_fetcher = _FixtureHTTPFetcher(pages)
    verifier = WebVerifier(
        search_provider=search_provider, http_client=http_fetcher, max_candidates=2
    )

    temp_preds: list[bool] = []
    temp_labels: list[bool] = []
    dated_count = 0
    fetched_count = 0
    auth_count = 0

    for case in temporal_cases:
        decision = asyncio.run(
            classify_temporal_intent(case["query"], reference_year=reference_year)
        )
        temp_preds.append(decision.should_search_web)
        temp_labels.append(bool(case["should_search_web"]))
        if decision.should_search_web:
            sources, _warnings = verifier.discover_and_fetch(case["query"])
            fetched_count += len(sources)
            dated_count += sum(1 for s in sources if s.published_at)
            auth_count += sum(1 for s in sources if s.authority != SourceAuthority.UNKNOWN)

    conf_preds: list[bool] = []
    conf_labels: list[bool] = []
    for case in conflict_cases:
        comp = compare_claim_texts(
            document_claim=case["document_claim"],
            web_claim=case["web_claim"],
            document_date=case.get("document_date"),
            web_date=case.get("web_date"),
        )
        conf_preds.append(comp.status.value in ("conflict", "superseded"))
        conf_labels.append(bool(case["is_conflict"]))

    return {
        "status": "completed",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset_name": dataset_dir.name,
        "fixture_mode": "mocked_search_and_http_boundary_no_oracle_ids",
        "temporal_intent": binary_classification_metrics(temp_preds, temp_labels),
        "conflict_detection": binary_classification_metrics(conf_preds, conf_labels),
        "fetched_pages": fetched_count,
        "source_date_coverage": round(dated_count / fetched_count, 4) if fetched_count else 0.0,
        "authoritative_source_rate": round(auth_count / fetched_count, 4) if fetched_count else 0.0,
    }
