"""Test helpers including DeterministicTestEmbedder (tests only; never used in production)."""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np

from knowledge_radar.domain.enums import ProviderId
from knowledge_radar.domain.models import TokenUsage
from knowledge_radar.generation.providers import LLMResponse
from knowledge_radar.ingestion.chunking import RegexTokenCounter
from knowledge_radar.retrieval.embeddings import l2_normalize
from knowledge_radar.web.safe_http import SafeHTTPResponse
from knowledge_radar.web.search import SearchResult

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


class DeterministicTestEmbedder:
    """Explicit test-only deterministic embedder with optional synonym groups for unit/CI tests."""

    def __init__(
        self,
        dimension: int = 64,
        synonym_groups: list[set[str]] | None = None,
    ) -> None:
        self.model_name = "deterministic-test-embedder"
        self.model_version = "test-1"
        self.dimension = dimension
        self._synonym_map: dict[str, str] = {}
        for idx, group in enumerate(synonym_groups or []):
            canonical = f"__syn_{idx}"
            for word in group:
                self._synonym_map[word.lower()] = canonical

    def _encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            mapped = self._synonym_map.get(tok, tok)
            digest = hashlib.sha256(mapped.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[slot] += sign
        norm = math.sqrt(float(np.dot(vec, vec)))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return l2_normalize(np.vstack([self._encode(t) for t in texts]))

    def embed_query(self, query: str) -> np.ndarray:
        return l2_normalize(self._encode(query))


class FakeLLMClient:
    """Scriptable async LLM client for integration, security, and evaluation tests."""

    def __init__(
        self,
        reply: str = "Supported fact [E1].",
        *,
        provider: ProviderId = ProviderId.GEMINI,
        model: str = "fake-model",
        finish_reason: str | None = "stop",
        token_usage: TokenUsage | None = None,
        fail_with: list[Exception] | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.reply = reply
        self.finish_reason = finish_reason
        self.token_usage = token_usage or TokenUsage(
            prompt_tokens=None, completion_tokens=None, total_tokens=None
        )
        self._fail_queue = list(fail_with or [])
        self.calls: list[list[dict[str, str]]] = []

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls.append(messages)
        if self._fail_queue:
            raise self._fail_queue.pop(0)
        return LLMResponse(
            text=self.reply,
            provider=self.provider,
            model=self.model,
            finish_reason=self.finish_reason,
            token_usage=self.token_usage,
        )


class FakeSearchProvider:
    name = "fake_search"

    def __init__(self, results: list[SearchResult]) -> None:
        self._results = results
        self.queries: list[str] = []

    def search(self, query: str, *, max_results: int = 3) -> list[SearchResult]:
        self.queries.append(query)
        return self._results[:max_results]


class FakeHTTPFetcher:
    def __init__(self, pages: dict[str, SafeHTTPResponse]) -> None:
        self._pages = pages
        self.requested_urls: list[str] = []

    def get(self, url: str, *, headers: dict[str, str] | None = None) -> SafeHTTPResponse:
        self.requested_urls.append(url)
        return self._pages[url]


def make_regex_token_counter() -> RegexTokenCounter:
    return RegexTokenCounter()
