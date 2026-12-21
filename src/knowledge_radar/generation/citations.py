"""Evidence ID assignment and strict post-generation citation validation."""

from __future__ import annotations

import re

from knowledge_radar.domain.models import Citation, EvidenceItem

# Matches valid evidence-ID format [E1] as well as multi-ID brackets like [E1, E2].
_EVIDENCE_BRACKET_RE = re.compile(r"\[([Ee]\d+(?:\s*,\s*[Ee]\d+)*)\]")
# Flags invalid/legacy citation tokens like [Doc 1], [Source: ...], [99] that do not match E-IDs.
_LEGACY_CITATION_RE = re.compile(
    r"\[(Doc\s*\d+|Source:[^\]]+|Page\s*\d+|\d+)\]",
    re.IGNORECASE,
)


def extract_cited_ids(text: str) -> list[str]:
    """Return ordered unique uppercase evidence IDs referenced in answer text."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _EVIDENCE_BRACKET_RE.finditer(text):
        for raw_id in match.group(1).split(","):
            norm = raw_id.strip().upper()
            if norm and norm not in seen:
                seen.add(norm)
                ordered.append(norm)
    return ordered


def extract_legacy_invalid_citations(text: str) -> list[str]:
    return [m.group(0) for m in _LEGACY_CITATION_RE.finditer(text)]


def validate_citations(
    answer_text: str,
    evidence: list[EvidenceItem],
    *,
    strip_invalid: bool = False,
) -> tuple[str, list[Citation], list[str]]:
    """Validate every cited ID against retrieved evidence and map back to provenance.

    Returns (possibly_cleaned_answer, all_citation_records, invalid_citation_tokens).
    """
    evidence_map = {item.evidence_id.upper(): item for item in evidence}
    cited_ids = extract_cited_ids(answer_text)
    legacy_invalid = extract_legacy_invalid_citations(answer_text)

    citations: list[Citation] = []
    invalid_tokens: list[str] = []

    for cid in cited_ids:
        item = evidence_map.get(cid)
        if item is None:
            invalid_tokens.append(f"[{cid}]")
            citations.append(
                Citation(
                    evidence_id=cid,
                    valid=False,
                    reason="Evidence ID does not exist in the retrieved evidence set.",
                )
            )
            continue
        prov = item.provenance
        excerpt = item.text[:220].strip() + ("..." if len(item.text) > 220 else "")
        citations.append(
            Citation(
                evidence_id=item.evidence_id,
                valid=True,
                document_id=item.document_id,
                logical_source_key=prov.original_filename or prov.canonical_url or item.document_id,
                original_filename=prov.original_filename,
                source_label=prov.source_label,
                source_type=prov.source_type,
                page_number=prov.page_number,
                section_path=list(prov.section_path),
                table_id=prov.table_id,
                figure_id=prov.figure_id,
                canonical_url=prov.canonical_url,
                fetched_url=prov.fetched_url,
                claimed_canonical_url=prov.claimed_canonical_url,
                web_content_hash=prov.web_content_hash,
                start_time_seconds=prov.start_time_seconds,
                end_time_seconds=prov.end_time_seconds,
                published_at=prov.published_at,
                modified_at=prov.modified_at,
                authority=prov.authority,
                bbox=prov.bbox,
                link_targets=list(prov.link_targets),
                offset_quality=prov.offset_quality,
                excerpt=excerpt,
            )
        )

    for token in legacy_invalid:
        invalid_tokens.append(token)
        citations.append(
            Citation(
                evidence_id=token.strip("[]"),
                valid=False,
                reason="Non-standard citation format; only provided [E#] evidence IDs are valid.",
            )
        )

    cleaned_answer = answer_text
    if strip_invalid and invalid_tokens:
        for token in invalid_tokens:
            cleaned_answer = cleaned_answer.replace(token, "").replace("  ", " ")
        cleaned_answer = cleaned_answer.strip()

    return cleaned_answer, citations, invalid_tokens
