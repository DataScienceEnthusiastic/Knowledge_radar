"""Search-provider interface for web discovery (search results are never treated as verified facts)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from knowledge_radar.logging import get_logger, redact_secrets

logger = get_logger("web.search")

DDGS: Any = None
try:
    from duckduckgo_search import DDGS as _ImportedDDGS

    DDGS = _ImportedDDGS
except ImportError:
    DDGS = None

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_WINDOWS_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s]+")
_UNIX_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}")
_INTERNAL_ID_RE = re.compile(r"\b(?:doc|ver|chk|job|sess|trn)_[0-9a-f]{8,}\b", re.I)
_LONG_QUOTED_RE = re.compile(r'"[^"]{60,}"|\'[^\']{60,}\'')
_MAX_SEARCH_QUERY_CHARS = 180


def sanitize_search_query(query: str) -> str:
    """Strip secrets, emails, local paths, internal IDs, and long pasted excerpts before external search."""
    cleaned = redact_secrets(query.strip())
    cleaned = _LONG_QUOTED_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = _WINDOWS_PATH_RE.sub(" ", cleaned)
    cleaned = _UNIX_PATH_RE.sub(" ", cleaned)
    cleaned = _INTERNAL_ID_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:_MAX_SEARCH_QUERY_CHARS].strip()


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, *, max_results: int = 3) -> list[SearchResult]: ...


class DuckDuckGoSearchProvider:
    """Discovery-only web search using DuckDuckGo with bounded retries and query minimization."""

    name = "duckduckgo"

    def __init__(self, *, max_retries: int = 2, base_delay_seconds: float = 0.5) -> None:
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds

    def search(self, query: str, *, max_results: int = 3) -> list[SearchResult]:
        minimized = sanitize_search_query(query)
        if not minimized:
            return []
        if DDGS is None:
            logger.warning("ddgs_unavailable")
            return []

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                results: list[SearchResult] = []
                with DDGS() as ddgs:
                    raw = ddgs.text(minimized, max_results=max_results) or []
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
