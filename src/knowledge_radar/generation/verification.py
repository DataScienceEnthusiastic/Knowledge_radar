"""Claim-level verification with deterministic citation checks and bounded concurrent entailment."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Protocol

from knowledge_radar.domain.enums import ClaimStatus, VerificationStatus
from knowledge_radar.domain.models import (
    ClaimVerification,
    EvidenceItem,
    TokenUsage,
    VerificationResult,
)
from knowledge_radar.generation.citations import extract_cited_ids, validate_citations
from knowledge_radar.generation.prompts import build_claim_verification_messages
from knowledge_radar.generation.providers import LLMProviderClient
from knowledge_radar.ingestion.chunking import split_sentences

_FACTUAL_MARKER_RE = re.compile(
    r"(\b\d+(?:[.,]\d+)?%?\b|\$\d+|\b(?:19|20)\d{2}\b|\b(?:not|never|no|cannot|approved|rejected|increased|decreased)\b)",
    re.IGNORECASE,
)


def sum_token_usages(usages: list[TokenUsage]) -> TokenUsage:
    """Sum token usages strictly; return None if any contributing stage omitted provider usage."""
    if not usages:
        return TokenUsage(prompt_tokens=None, completion_tokens=None, total_tokens=None)
    p_vals = [u.prompt_tokens for u in usages]
    c_vals = [u.completion_tokens for u in usages]
    t_vals = [u.total_tokens for u in usages]
    p_sum = sum(v for v in p_vals if v is not None) if all(v is not None for v in p_vals) else None
    c_sum = sum(v for v in c_vals if v is not None) if all(v is not None for v in c_vals) else None
    t_sum = sum(v for v in t_vals if v is not None) if all(v is not None for v in t_vals) else None
    return TokenUsage(prompt_tokens=p_sum, completion_tokens=c_sum, total_tokens=t_sum)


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

    async def verify_claim_with_usage(
        self, claim_text: str, cited_evidence: list[EvidenceItem]
    ) -> tuple[ClaimStatus, str, TokenUsage]:
        messages = build_claim_verification_messages(claim_text, cited_evidence)
        response = await self._client.complete(
            messages, temperature=0.0, max_tokens=200, json_mode=True
        )
        try:
            parsed = json.loads(response.text)
            verdict = str(parsed.get("verdict", "")).lower().strip()
            reason = str(parsed.get("reason", "")).strip() or "Verifier provided no detail."
        except (ValueError, TypeError):
            return (
                ClaimStatus.NOT_VERIFIED,
                "Claim verifier returned unparseable JSON.",
                response.token_usage,
            )

        if verdict == "supported":
            return ClaimStatus.SUPPORTED, reason, response.token_usage
        if verdict == "contradicted":
            return ClaimStatus.CONTRADICTED, reason, response.token_usage
        if verdict == "unsupported":
            return ClaimStatus.UNSUPPORTED, reason, response.token_usage
        return (
            ClaimStatus.NOT_VERIFIED,
            f"Unrecognized verifier verdict '{verdict}'.",
            response.token_usage,
        )

    async def verify_claim(
        self, claim_text: str, cited_evidence: list[EvidenceItem]
    ) -> tuple[ClaimStatus, str]:
        status, reason, _usage = await self.verify_claim_with_usage(claim_text, cited_evidence)
        return status, reason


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

    verifier_usages: list[TokenUsage] = []
    if verifier is not None and pending_llm:
        semaphore = asyncio.Semaphore(max(1, max_concurrency))
        with_usage_fn = getattr(verifier, "verify_claim_with_usage", None)

        async def _check_one(
            offset: int, claim_text: str, cited_items: list[EvidenceItem]
        ) -> tuple[int, ClaimVerification, TokenUsage]:
            async with semaphore:
                if callable(with_usage_fn):
                    status, reason, usage = await with_usage_fn(claim_text, cited_items)
                else:
                    status, reason = await verifier.verify_claim(claim_text, cited_items)
                    usage = TokenUsage()
            return (
                offset,
                ClaimVerification(
                    claim_index=offset + 1,
                    claim_text=claim_text,
                    cited_evidence_ids=[e.evidence_id for e in cited_items],
                    status=status,
                    reason=reason,
                    verifier_model=verifier.name,
                ),
                usage,
            )

        checked = await asyncio.gather(
            *(_check_one(off, txt, items) for off, txt, items in pending_llm)
        )
        for off, rec, usage in checked:
            claim_results[off] = rec
            verifier_usages.append(usage)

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
        token_usage=sum_token_usages(verifier_usages),
    )
