"""Human-labelled claim-entailment calibration runner (never fabricates human labels)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evaluation.metrics import binary_classification_metrics
from knowledge_radar.domain.enums import ClaimStatus, SourceType
from knowledge_radar.domain.models import EvidenceItem, Provenance
from knowledge_radar.generation.verification import ClaimVerifier

VALID_LABELS = frozenset(
    {
        "supported",
        "unsupported",
        "contradicted",
        "insufficient_evidence",
        "citation_irrelevant",
        "numeric_date_unit_mismatch",
        "negation_mismatch",
    }
)


def _sha256_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def verify_blind_packet_integrity(calibration_dir: Path) -> tuple[bool, list[str]]:
    """Verify annotator files remain blind, generator manifest is absent, and commitments match."""
    errors: list[str] = []
    manifest_in_repo = calibration_dir / "private_generator_manifest.jsonl"
    if manifest_in_repo.exists():
        errors.append("private_generator_manifest.jsonl must not reside in the public repository.")
    commitment_path = calibration_dir / "commitment.json"
    if not commitment_path.is_file():
        return False, [*errors, "Missing commitment.json"]
    commitment = json.loads(commitment_path.read_text(encoding="utf-8"))
    checks = (
        ("annotator_a_blind.jsonl", "annotator_a_blind_sha256_lf"),
        ("annotator_b_blind.jsonl", "annotator_b_blind_sha256_lf"),
        ("unlabelled_candidates.jsonl", "unlabelled_candidates_sha256_lf"),
    )
    for fname, key in checks:
        fpath = calibration_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing {fname}")
            continue
        rows = [
            json.loads(line)
            for line in fpath.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if any("expected_issue_type" in r or "generator_intent" in r for r in rows):
            errors.append(f"Label leakage detected in {fname}")
        if commitment.get("label_lock_status") == "unlocked_unlabelled":
            actual_hash = _sha256_lf(fpath)
            if actual_hash != commitment.get(key):
                errors.append(
                    f"Hash mismatch for {fname}: expected {commitment.get(key)}, got {actual_hash}"
                )
    return not errors, errors


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float | None:
    """Compute Cohen's kappa for two independent human annotators."""
    if not labels_a or len(labels_a) != len(labels_b):
        return None
    n = len(labels_a)
    observed = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    categories = set(counts_a) | set(counts_b)
    expected = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)
    if expected >= 1.0:
        return 1.0
    return round((observed - expected) / (1.0 - expected), 4)


def run_calibration_evaluation(
    dataset_path: Path,
    *,
    second_annotator_path: Path | None = None,
    verifier: ClaimVerifier | None = None,
) -> dict[str, Any]:
    """Evaluate a ClaimVerifier strictly against human-labelled rows.

    Returns status='not_run' honestly if human_label fields are absent or null.
    """
    if not dataset_path.is_file():
        return {
            "status": "not_run",
            "reason": f"Calibration dataset not found at {dataset_path}.",
            "human_labels_present": False,
        }

    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if second_annotator_path is not None and second_annotator_path.is_file():
        by_id = {
            r["id"]: r
            for r in (
                json.loads(line)
                for line in second_annotator_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
        for row in rows:
            match = by_id.get(row.get("id"))
            if match:
                row.setdefault("second_human_label", match.get("second_human_label"))
                row.setdefault("second_annotator_id", match.get("second_annotator_id"))
    labelled = [r for r in rows if r.get("human_label") in VALID_LABELS and r.get("annotator_id")]
    if not labelled or len(labelled) < len(rows):
        return {
            "status": "not_run",
            "reason": (
                f"Dataset has {len(labelled)}/{len(rows)} human-labelled rows. "
                "Human annotation (human_label + annotator_id) is required; "
                "no synthetic or model-generated labels may substitute."
            ),
            "human_labels_present": bool(labelled),
            "rows_total": len(rows),
            "rows_human_labelled": len(labelled),
            "timestamp_utc": datetime.now(UTC).isoformat(),
        }

    if verifier is None:
        return {
            "status": "not_run",
            "reason": "No ClaimVerifier configured; pass an LLMClaimVerifier with live credentials.",
            "human_labels_present": True,
            "rows_human_labelled": len(labelled),
        }

    pred_flagged: list[bool] = []
    gold_flagged: list[bool] = []
    confusion: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    ann_a: list[str] = []
    ann_b: list[str] = []

    for row in labelled:
        ev_text = str(row.get("evidence_text") or "")
        ev_items = (
            [
                EvidenceItem(
                    evidence_id=str(row.get("cited_evidence_id") or "E1"),
                    chunk_id="cal_chk",
                    document_id="cal_doc",
                    text=ev_text,
                    token_count=max(1, len(ev_text.split())),
                    provenance=Provenance(
                        document_id="cal_doc",
                        document_version_id="v1",
                        source_type=SourceType.TEXT,
                        source_label="calibration",
                    ),
                )
            ]
            if ev_text.strip()
            else []
        )
        if ev_items:
            status, reason = asyncio.run(verifier.verify_claim(str(row["claim"]), ev_items))
        else:
            status, reason = ClaimStatus.UNSUPPORTED, "Empty cited evidence."

        is_pred_bad = status in (ClaimStatus.UNSUPPORTED, ClaimStatus.CONTRADICTED)
        gold_label = str(row["human_label"])
        is_gold_bad = gold_label != "supported"
        pred_flagged.append(is_pred_bad)
        gold_flagged.append(is_gold_bad)
        confusion[f"gold={gold_label}|pred={status.value}"] += 1
        if is_pred_bad != is_gold_bad:
            failures.append(
                {
                    "id": row["id"],
                    "claim": row["claim"],
                    "human_label": gold_label,
                    "predicted": status.value,
                    "reason": reason,
                }
            )
        if row.get("second_human_label") in VALID_LABELS and row.get("second_annotator_id"):
            ann_a.append(gold_label)
            ann_b.append(str(row["second_human_label"]))

    return {
        "status": "completed",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "verifier": verifier.name,
        "rows_evaluated": len(labelled),
        "unsupported_detection": binary_classification_metrics(pred_flagged, gold_flagged),
        "confusion_matrix": dict(sorted(confusion.items())),
        "inter_annotator_kappa": cohens_kappa(ann_a, ann_b) if ann_a else None,
        "failure_examples": failures[:15],
    }
