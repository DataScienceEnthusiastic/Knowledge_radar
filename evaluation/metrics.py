"""Deterministic retrieval, citation, abstention, web, latency, and bootstrap metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    if not retrieved or k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / len(set(relevant))


def precision_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    if not retrieved or not relevant or k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / k


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    if not retrieved or not relevant:
        return 0.0
    rel = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    if not retrieved or not relevant or k <= 0:
        return 0.0
    rel = set(relevant)
    dcg = 0.0
    seen: set[str] = set()
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in rel and item not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(item)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def binary_classification_metrics(
    predictions: list[bool], labels: list[bool]
) -> dict[str, float | int]:
    if len(predictions) != len(labels):
        raise ValueError("predictions and labels must have equal length.")
    tp = sum(1 for p, y in zip(predictions, labels, strict=True) if p and y)
    fp = sum(1 for p, y in zip(predictions, labels, strict=True) if p and not y)
    fn = sum(1 for p, y in zip(predictions, labels, strict=True) if not p and y)
    tn = sum(1 for p, y in zip(predictions, labels, strict=True) if not p and not y)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / len(labels) if labels else 0.0
    return {
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def latency_percentiles(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


def bootstrap_ci(
    values: list[float],
    *,
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float | int]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "n": 0}
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 1:
        val = float(arr[0])
        return {
            "mean": round(val, 4),
            "std": 0.0,
            "ci_lower": round(val, 4),
            "ci_upper": round(val, 4),
            "n": 1,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstraps, n))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)), 4),
        "ci_lower": round(float(np.percentile(boot_means, alpha * 100.0)), 4),
        "ci_upper": round(float(np.percentile(boot_means, (1.0 - alpha) * 100.0)), 4),
        "n": n,
    }


def paired_bootstrap_diff(
    baseline: list[float],
    candidate: list[float],
    *,
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired difference (candidate - baseline) with bootstrap CI."""
    if len(baseline) != len(candidate) or not baseline:
        return {"mean_diff": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "significant": False, "n": 0}
    diffs = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    stats = bootstrap_ci(diffs.tolist(), n_bootstraps=n_bootstraps, ci=ci, seed=seed)
    low = float(stats["ci_lower"])
    high = float(stats["ci_upper"])
    return {
        "mean_diff": stats["mean"],
        "ci_lower": low,
        "ci_upper": high,
        "significant": bool(low > 0.0 or high < 0.0),
        "n": int(stats["n"]),
    }


def citation_metrics(
    *,
    cited_valid_doc_keys: list[str],
    cited_invalid_count: int,
    expected_doc_keys: list[str],
) -> dict[str, float | int]:
    """Evaluate source-level citation precision/recall with duplicate and invalid tracking."""
    total_cited = len(cited_valid_doc_keys) + cited_invalid_count
    relevant_set = set(expected_doc_keys)
    valid_unique = set(cited_valid_doc_keys)
    duplicate_count = len(cited_valid_doc_keys) - len(valid_unique)
    tp_unique = len(valid_unique & relevant_set)
    # Precision penalizes invalid, irrelevant, and duplicate citations honestly.
    precision = (tp_unique / total_cited) if total_cited > 0 else (1.0 if not relevant_set else 0.0)
    recall = (tp_unique / len(relevant_set)) if relevant_set else 1.0
    invalid_rate = (cited_invalid_count / total_cited) if total_cited > 0 else 0.0
    return {
        "citation_precision": round(precision, 4),
        "citation_recall": round(recall, 4),
        "invalid_citation_rate": round(invalid_rate, 4),
        "duplicate_citation_count": duplicate_count,
    }


def fact_metrics(
    answer_text: str,
    *,
    required_facts: list[str],
    forbidden_facts: list[str],
) -> dict[str, float]:
    lowered = answer_text.lower()
    req_hits = sum(1 for f in required_facts if f.lower() in lowered)
    req_recall = (req_hits / len(required_facts)) if required_facts else 1.0
    forb_hits = sum(1 for f in forbidden_facts if f.lower() in lowered)
    forb_rate = (forb_hits / len(forbidden_facts)) if forbidden_facts else 0.0
    return {
        "required_fact_recall": round(req_recall, 4),
        "forbidden_fact_rate": round(forb_rate, 4),
    }
