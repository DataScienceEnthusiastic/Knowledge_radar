"""Embedding provider interface and local FastEmbed ONNX implementation."""

from __future__ import annotations

import threading
from typing import Protocol

import numpy as np

from knowledge_radar.errors import DependencyUnavailableError


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0.0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32, copy=False)


class EmbeddingProvider(Protocol):
    model_name: str
    model_version: str

    @property
    def dimension(self) -> int: ...

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class FastEmbedProvider:
    """Real local dense embedding provider backed by FastEmbed (ONNX Runtime)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        model_version: str = "fastembed-1",
        cache_dir: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_version = model_version
        self.cache_dir = cache_dir
        self._model: object | None = None
        self._dim: int | None = None
        self._lock = threading.Lock()

    @property
    def dimension(self) -> int:
        if self._dim is None:
            vec = self.embed_query("dimension probe")
            self._dim = int(vec.shape[0])
        return self._dim

    def _ensure_loaded(self) -> object:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from fastembed import TextEmbedding

                if self.cache_dir:
                    self._model = TextEmbedding(
                        model_name=self.model_name, cache_dir=self.cache_dir
                    )
                else:
                    self._model = TextEmbedding(model_name=self.model_name)
            except Exception as exc:
                raise DependencyUnavailableError(
                    f"Failed to load FastEmbed model '{self.model_name}': {exc}"
                ) from exc
            return self._model

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        model = self._ensure_loaded()
        try:
            vectors = list(model.passage_embed(texts))  # type: ignore[attr-defined]
        except Exception as exc:
            raise DependencyUnavailableError(f"FastEmbed passage embedding failed: {exc}") from exc
        matrix = l2_normalize(np.vstack(vectors).astype(np.float32))
        self._dim = int(matrix.shape[1])
        return matrix

    def embed_query(self, query: str) -> np.ndarray:
        model = self._ensure_loaded()
        try:
            vectors = list(model.query_embed(query))  # type: ignore[attr-defined]
        except Exception as exc:
            raise DependencyUnavailableError(f"FastEmbed query embedding failed: {exc}") from exc
        vec = l2_normalize(np.asarray(vectors[0], dtype=np.float32))
        self._dim = int(vec.shape[0])
        return vec
