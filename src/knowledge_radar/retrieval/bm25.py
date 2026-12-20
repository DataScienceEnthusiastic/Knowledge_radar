"""Inverted-index Okapi BM25 lexical retriever with technical-identifier tokenization."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# Preserve dotted/hyphenated identifiers (e.g. CVE-2025-1234, v2.4, io_uring) plus sub-tokens.
_COMPOUND_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[._\-/][a-zA-Z0-9]+)*")
_SUB_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize_bm25(text: str) -> list[str]:
    lowered = text.lower()
    tokens: list[str] = []
    for match in _COMPOUND_TOKEN_RE.findall(lowered):
        tokens.append(match)
        if any(sep in match for sep in (".", "_", "-", "/")):
            sub_parts = _SUB_TOKEN_RE.findall(match)
            if len(sub_parts) > 1:
                tokens.extend(sub_parts)
    return tokens


class BM25InvertedIndex:
    """Okapi BM25 index using posting lists so query scoring visits only matching documents."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.num_docs: int = 0
        self.avg_doc_len: float = 1.0
        self.doc_lengths: np.ndarray = np.empty(0, dtype=np.float32)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.idf: dict[str, float] = {}

    @classmethod
    def build(cls, texts: list[str], *, k1: float = 1.2, b: float = 0.75) -> BM25InvertedIndex:
        index = cls(k1=k1, b=b)
        index.num_docs = len(texts)
        if index.num_docs == 0:
            return index

        lengths = np.zeros(index.num_docs, dtype=np.float32)
        postings: dict[str, list[tuple[int, int]]] = {}
        for doc_idx, text in enumerate(texts):
            tokens = tokenize_bm25(text)
            lengths[doc_idx] = float(len(tokens))
            term_counts = Counter(tokens)
            for term, tf in term_counts.items():
                postings.setdefault(term, []).append((doc_idx, tf))

        index.doc_lengths = lengths
        index.avg_doc_len = float(lengths.mean()) or 1.0
        index.postings = postings
        for term, plist in postings.items():
            df = len(plist)
            index.idf[term] = math.log((index.num_docs - df + 0.5) / (df + 0.5) + 1.0)
        return index

    def search(self, query: str, *, top_k: int = 20) -> list[tuple[int, float]]:
        """Return up to top_k (doc_idx, score) pairs sorted descending with positive score."""
        if self.num_docs == 0 or top_k <= 0:
            return []
        query_tokens = tokenize_bm25(query)
        if not query_tokens:
            return []

        scores: dict[int, float] = {}
        seen_terms: set[str] = set()
        for token in query_tokens:
            if token in seen_terms:
                continue
            seen_terms.add(token)
            plist = self.postings.get(token)
            if not plist:
                continue
            idf_val = self.idf[token]
            for doc_idx, tf in plist:
                len_norm = (
                    1.0 - self.b + self.b * (float(self.doc_lengths[doc_idx]) / self.avg_doc_len)
                )
                num = tf * (self.k1 + 1.0)
                denom = tf + self.k1 * len_norm
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf_val * (num / denom)

        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        return [(idx, round(score, 6)) for idx, score in ranked[:top_k] if score > 0.0]
