"""Search-provider interface for web discovery (search results are never treated as verified facts)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

from knowledge_radar.logging import get_logger

logger = get_logger("web.search")

try:
    from duckduckgo_search import DDGS
except ImportError:
    DDGS = None


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, *, max_results: int = 3) -> list[SearchResult]: ...


class DuckDuckGoSearchProvider:
    """Discovery-only web search using DuckDuckGo with bounded retries and backoff."""

    name = "duckduckgo"

    def __init__(self, *, max_retries: int = 2, base_delay_seconds: float = 0.5) -> None:
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds

    def search(self, query: str, *, max_results: int = 3) -> list[SearchResult]:
        if not query or not query.strip():
            return []
        if DDGS is None:
            logger.warning("ddgs_unavailable")
            return []

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                results: list[SearchResult] = []
                with DDGS() as ddgs:
                    raw = ddgs.text(query.strip(), max_results=max_results) or []
                    for item in raw:
                        url = str(item.get("href") or item.get("link") or "").strip()
                        if not url:
                            continue
                        results.append(
                            SearchResult(
                                title=str(item.get("title") or "Untitled").strip(),
                                url=url,
                                snippet=str(item.get("body") or item.get("snippet") or "").strip(),
                            )
                        )
                return results
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(self.base_delay_seconds * (2**attempt))
        logger.warning(
            "ddgs_search_failed",
            extra={"fields": {"error": type(last_exc).__name__ if last_exc else "unknown"}},
        )
        return []
