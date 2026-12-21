"""Dataset schema validation, exact hashing, count checks, and cross-split leakage detection."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

_REQUIRED_CASE_FIELDS = (
    "id",
    "split",
    "category",
    "query",
    "answerable",
    "temporal",
    "relevant_sources",
    "relevant_evidence_substrings",
    "required_facts",
    "forbidden_facts",
)


_TEXT_EXTENSIONS = frozenset({".md", ".txt", ".json", ".jsonl", ".csv", ".yaml", ".yml"})


def compute_dataset_hash(dataset_dir: Path) -> str:
    """Platform-stable SHA-256 over dataset files (LF-normalized for text files)."""
    hasher = hashlib.sha256()
    for path in sorted(p for p in dataset_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(dataset_dir).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\x00")
        raw = path.read_bytes()
        if path.suffix.lower() in _TEXT_EXTENSIONS:
            raw = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        hasher.update(raw)
        hasher.update(b"\x00")
    return hasher.hexdigest()[:16]


def load_cases(cases_path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(json.loads(line))
    return cases


def _word_shingles(text: str, k: int = 5) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def validate_dataset(dataset_dir: Path) -> dict[str, Any]:
    """Validate dataset manifest, nested/binary documents, case schemas, and split leakage."""
    errors: list[str] = []
    manifest_path = dataset_dir / "manifest.json"
    cases_path = dataset_dir / "cases.jsonl"
    docs_dir = dataset_dir / "documents"

    if not manifest_path.is_file():
        return {"valid": False, "errors": [f"Missing {manifest_path}"], "counts": {}}
    if not cases_path.is_file():
        return {"valid": False, "errors": [f"Missing {cases_path}"], "counts": {}}
    if not docs_dir.is_dir():
        return {"valid": False, "errors": [f"Missing {docs_dir}"], "counts": {}}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    doc_files_rel = {p.relative_to(docs_dir).as_posix() for p in docs_dir.rglob("*") if p.is_file()}
    cases = load_cases(cases_path)

    seen_ids: set[str] = set()
    category_counts: dict[str, int] = {}
    split_counts: dict[str, int] = {}
    split_sources: dict[str, set[str]] = {}
    split_queries: dict[str, list[str]] = {}

    for case in cases:
        cid = str(case.get("id", ""))
        if not cid or cid in seen_ids:
            errors.append(f"Duplicate or missing case id: {cid!r}")
        seen_ids.add(cid)
        for field in _REQUIRED_CASE_FIELDS:
            if field not in case:
                errors.append(f"Case {cid} missing required field '{field}'")

        split = str(case.get("split", ""))
        cat = str(case.get("category", ""))
        split_counts[split] = split_counts.get(split, 0) + 1
        category_counts[cat] = category_counts.get(cat, 0) + 1
        split_queries.setdefault(split, []).append(str(case.get("query", "")))

        for src in case.get("relevant_sources", []):
            if src not in doc_files_rel:
                errors.append(f"Case {cid} references missing document '{src}'")
            split_sources.setdefault(split, set()).add(src)

        if case.get("answerable") and not case.get("relevant_sources") and not case.get("temporal"):
            errors.append(f"Answerable non-temporal case {cid} has no relevant_sources")
        if not case.get("answerable") and case.get("relevant_sources"):
            errors.append(f"Unanswerable case {cid} must not specify relevant_sources")

    val_sources = split_sources.get("validation", set())
    test_sources = split_sources.get("test", set())
    source_overlap = sorted(val_sources & test_sources)
    if source_overlap:
        errors.append(f"Document leakage across validation/test splits: {source_overlap}")

    val_shingles = [(q, _word_shingles(q, k=4)) for q in split_queries.get("validation", [])]
    for t_q in split_queries.get("test", []):
        t_sh = _word_shingles(t_q, k=4)
        for v_q, v_sh in val_shingles:
            if t_sh and v_sh:
                jacc = len(t_sh & v_sh) / len(t_sh | v_sh)
                if jacc >= 0.85:
                    errors.append(
                        f"Near-duplicate query leakage ({jacc:.2f}): val={v_q!r} vs test={t_q!r}"
                    )

    if manifest.get("document_count") != len(doc_files_rel):
        errors.append(
            f"Manifest document_count ({manifest.get('document_count')}) "
            f"!= actual ({len(doc_files_rel)})"
        )
    if manifest.get("case_count") != len(cases):
        errors.append(
            f"Manifest case_count ({manifest.get('case_count')}) != actual ({len(cases)})"
        )

    conv_count = 0
    conv_path = dataset_dir / "conversation_cases.jsonl"
    if conv_path.is_file():
        conv_count = len(load_cases(conv_path))
    iso_count = 0
    iso_path = dataset_dir / "tenant_isolation_cases.jsonl"
    if iso_path.is_file():
        iso_count = len(load_cases(iso_path))

    return {
        "valid": not errors,
        "errors": errors,
        "dataset_hash": compute_dataset_hash(dataset_dir),
        "manifest": manifest,
        "counts": {
            "documents": len(doc_files_rel),
            "cases": len(cases),
            "conversation_cases": conv_count,
            "tenant_isolation_cases": iso_count,
            "splits": split_counts,
            "categories": category_counts,
        },
    }
