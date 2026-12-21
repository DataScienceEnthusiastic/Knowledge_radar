"""Claim-level verification with deterministic citation checks and bounded concurrent entailment."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Protocol

from knowledge_radar.domain.enums import ClaimStatus, VerificationStatus
from knowledge_radar.domain.models import ClaimVerification, EvidenceItem, VerificationResult
from knowledge_radar.generation.citations import extract_cited_ids, validate_citations
from knowledge_radar.generation.prompts import build_claim_verification_messages
from knowledge_radar.generation.providers import LLMProviderClient
from knowledge_radar.ingestion.chunking import split_sentences

_FACTUAL_MARKER_RE = re.compile(
    r"(\b\d+(?:[.,]\d+)?%?\b|\$\d+|\b(?:19|20)\d{2}\b|\b(?:not|never|no|cannot|approved|rejected|increased|decreased)\b)",
    re.IGNORECASE,
)


class ClaimVerifier(Protocol):
    name: str

    async def verify_claim(
        self, claim_text: str, cited_evidence: list[EvidenceItem]
    ) -> tuple[ClaimStatus, str]: ...


class LLMClaimVerifier:
    """Entailment-based claim verifier using a configured LLM provider."""

    def __init__(self, client: LLMProviderClient) -> None:
        self._client = client
        self.name = f"llm:{client.provider.value}:{client.model}"

    async def verify_claim(
        self, claim_text: str, cited_evidence: list[EvidenceItem]
    ) -> tuple[ClaimStatus, str]:
        messages = build_claim_verification_messages(claim_text, cited_evidence)
        response = await self._client.complete(
            messages, temperature=0.0, max_tokens=200, json_mode=True
        )
        try:
            parsed = json.loads(response.text)
            verdict = str(parsed.get("verdict", "")).lower().strip()
            reason = str(parsed.get("reason", "")).strip() or "Verifier provided no detail."
        except (ValueError, TypeError):
            return ClaimStatus.NOT_VERIFIED, "Claim verifier returned unparseable JSON."

        if verdict == "supported":
            return ClaimStatus.SUPPORTED, reason
        if verdict == "contradicted":
            return ClaimStatus.CONTRADICTED, reason
        if verdict == "unsupported":
            return ClaimStatus.UNSUPPORTED, reason
        return ClaimStatus.NOT_VERIFIED, f"Unrecognized verifier verdict '{verdict}'."


def extract_claims(answer_text: str) -> list[str]:
    """Split an answer into candidate factual statements excluding markdown headings."""
    claims: list[str] = []
    for raw_line in answer_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("|---"):
            continue
        line = re.sub(r"^[\-\*\d\.]+\s+", "", line).strip()
        if not line:
            continue
        for sent in split_sentences(line):
            cleaned = sent.strip()
            if len(cleaned) >= 10:
                claims.append(cleaned)
    return claims


async def verify_answer(
    *,
    answer_text: str,
    evidence: list[EvidenceItem],
    verifier: ClaimVerifier | None = None,
    max_concurrency: int = 4,
) -> VerificationResult:
    """Verify answer citations and optionally check claim entailment with bounded concurrency.

    Without an entailment verifier, returns NOT_VERIFIED instead of fabricating a percentage.
    """
    if not evidence:
        return VerificationResult(
            status=VerificationStatus.INSUFFICIENT_EVIDENCE,
            claims=[],
            invalid_citations=[],
            uncited_factual_claims=0,
            verifier="deterministic_citation_only",
        )

    _cleaned, _citations, invalid_citations = validate_citations(answer_text, evidence)
    evidence_map = {item.evidence_id.upper(): item for item in evidence}
    raw_claims = extract_claims(answer_text)

    claim_results: list[ClaimVerification | None] = [None] * len(raw_claims)
    uncited_factual = 0
    pending_llm: list[tuple[int, str, list[EvidenceItem]]] = []

    for offset, claim_text in enumerate(raw_claims):
        idx = offset + 1
        cited_ids = extract_cited_ids(claim_text)
        valid_cited = [evidence_map[cid] for cid in cited_ids if cid in evidence_map]
        unknown_cited = [cid for cid in cited_ids if cid not in evidence_map]
        is_factual = bool(_FACTUAL_MARKER_RE.search(claim_text))

        if unknown_cited:
            claim_results[offset] = ClaimVerification(
                claim_index=idx,
                claim_text=claim_text,
                cited_evidence_ids=cited_ids,
                status=ClaimStatus.UNSUPPORTED,
                reason=f"References non-existent evidence IDs: {', '.join(unknown_cited)}.",
            )
            continue

        if not valid_cited:
            if is_factual:
                uncited_factual += 1
                claim_results[offset] = ClaimVerification(
                    claim_index=idx,
                    claim_text=claim_text,
                    cited_evidence_ids=[],
                    status=ClaimStatus.UNSUPPORTED,
                    reason="Factual claim has no valid evidence citation.",
                )
            else:
                claim_results[offset] = ClaimVerification(
                    claim_index=idx,
                    claim_text=claim_text,
                    cited_evidence_ids=[],
                    status=ClaimStatus.NOT_VERIFIED,
                    reason="No citation attached and no entailment check executed.",
                )
            continue

        if verifier is None:
            claim_results[offset] = ClaimVerification(
                claim_index=idx,
                claim_text=claim_text,
                cited_evidence_ids=[e.evidence_id for e in valid_cited],
                status=ClaimStatus.NOT_VERIFIED,
                reason=(
                    "Citation ID exists in retrieved set, but entailment verification "
                    "is not configured."
                ),
            )
            continue

        pending_llm.append((offset, claim_text, valid_cited))

    if verifier is not None and pending_llm:
        semaphore = asyncio.Semaphore(max(1, max_concurrency))

        async def _check_one(
            offset: int, claim_text: str, cited_items: list[EvidenceItem]
        ) -> tuple[int, ClaimVerification]:
            async with semaphore:
                status, reason = await verifier.verify_claim(claim_text, cited_items)
            return offset, ClaimVerification(
                claim_index=offset + 1,
                claim_text=claim_text,
                cited_evidence_ids=[e.evidence_id for e in cited_items],
                status=status,
                reason=reason,
                verifier_model=verifier.name,
            )

        checked = await asyncio.gather(
            *(_check_one(off, txt, items) for off, txt, items in pending_llm)
        )
        for off, rec in checked:
            claim_results[off] = rec

    finalized = [c for c in claim_results if c is not None]
    has_bad_claims = any(
        c.status in (ClaimStatus.UNSUPPORTED, ClaimStatus.CONTRADICTED) for c in finalized
    )
    if invalid_citations or has_bad_claims:
        overall = (
            VerificationStatus.UNVERIFIED_CLAIMS
            if verifier is not None or invalid_citations or uncited_factual > 0
            else VerificationStatus.PARTIALLY_VERIFIED
        )
    elif verifier is None:
        overall = VerificationStatus.NOT_VERIFIED
    elif finalized and all(c.status == ClaimStatus.SUPPORTED for c in finalized):
        overall = VerificationStatus.VERIFIED
    else:
        overall = VerificationStatus.PARTIALLY_VERIFIED

    return VerificationResult(
        status=overall,
        claims=finalized,
        invalid_citations=invalid_citations,
        uncited_factual_claims=uncited_factual,
        verifier=verifier.name if verifier is not None else "deterministic_citation_only",
    )
