"""Embedding provider interface and local FastEmbed ONNX implementation."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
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


def verify_model_checksums(
    cache_dir: str | None,
    model_name: str,
    expected_checksums: dict[str, str],
) -> None:
    """Verify SHA-256 digests of cached model files when checksums are configured."""
    if not expected_checksums or not cache_dir:
        return
    root = Path(cache_dir)
    if not root.exists():
        raise DependencyUnavailableError(
            f"Embedding cache directory '{cache_dir}' missing for checksum verification of '{model_name}'."
        )
    slug = model_name.split("/")[-1].lower()
    for filename, expected_hex in expected_checksums.items():
        matches = [p for p in root.rglob(filename) if slug in str(p).lower()]
        if not matches:
            raise DependencyUnavailableError(
                f"Expected model file '{filename}' for '{model_name}' not found in '{cache_dir}'."
            )
        actual = hashlib.sha256(matches[0].read_bytes()).hexdigest()
        if actual.lower() != expected_hex.strip().lower():
            raise DependencyUnavailableError(
                f"Checksum mismatch for model file '{filename}': expected {expected_hex}, got {actual}."
            )


class FastEmbedProvider:
    """Real local dense embedding provider backed by FastEmbed (ONNX Runtime)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        model_version: str = "fastembed-1",
        cache_dir: str | None = None,
        expected_checksums: dict[str, str] | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_version = model_version
        self.cache_dir = cache_dir
        self.expected_checksums = expected_checksums or {}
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
                    loaded_model = TextEmbedding(
                        model_name=self.model_name, cache_dir=self.cache_dir
                    )
                else:
                    loaded_model = TextEmbedding(model_name=self.model_name)
                if self.expected_checksums:
                    verify_model_checksums(self.cache_dir, self.model_name, self.expected_checksums)
                self._model = loaded_model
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
