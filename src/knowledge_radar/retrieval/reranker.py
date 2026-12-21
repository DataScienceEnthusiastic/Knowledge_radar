"""Optional real cross-encoder reranker backed by FastEmbed TextCrossEncoder."""

from __future__ import annotations

import threading
from typing import Protocol

from knowledge_radar.errors import DependencyUnavailableError


class RerankerProvider(Protocol):
    model_name: str

    def rerank(self, query: str, documents: list[str]) -> list[float]: ...


class FastEmbedCrossEncoderReranker:
    """Neural cross-encoder reranker using ONNX Runtime via FastEmbed."""

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        cache_dir: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model: object | None = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> object:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                if self.cache_dir:
                    self._model = TextCrossEncoder(
                        model_name=self.model_name, cache_dir=self.cache_dir
                    )
                else:
                    self._model = TextCrossEncoder(model_name=self.model_name)
            except Exception as exc:
                raise DependencyUnavailableError(
                    f"Failed to load cross-encoder reranker '{self.model_name}': {exc}"
                ) from exc
            return self._model

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        model = self._ensure_loaded()
        try:
            scores = list(model.rerank(query=query, documents=documents))  # type: ignore[attr-defined]
        except Exception as exc:
            raise DependencyUnavailableError(f"Cross-encoder reranking failed: {exc}") from exc
        return [float(s) for s in scores]
