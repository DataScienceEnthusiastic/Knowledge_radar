"""Temporal-intent classification, chunked web verification, heuristic authority, and claim comparison."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import urlparse

from knowledge_radar.domain.enums import (
    ConflictStatus,
    SourceAuthority,
    SourceType,
    TemporalIntent,
)
from knowledge_radar.domain.models import (
    ClaimComparison,
    EvidenceItem,
    Provenance,
    TemporalDecision,
    WebSource,
)
from knowledge_radar.errors import ExtractionFailureError, PayloadTooLargeError, SSRFError
from knowledge_radar.generation.prompts import build_temporal_classifier_messages
from knowledge_radar.generation.providers import LLMProviderClient
from knowledge_radar.ingestion.chunking import (
    TokenCounter,
    chunk_document,
    resolve_token_counter,
)
from knowledge_radar.ingestion.webpage import extract_webpage
from knowledge_radar.logging import get_logger
from knowledge_radar.retrieval.bm25 import BM25InvertedIndex
from knowledge_radar.web.safe_http import HTTPFetcher
from knowledge_radar.web.search import SearchProvider, sanitize_search_query

logger = get_logger("web.verification")

# Strictly technical/document-scoped phrases; generic verbs ("explain", "describe") never cancel freshness.
_STATIC_TECHNICAL_PATTERNS = (
    re.compile(
        r"\b(?:direct|alternating|electric|electrical|eddy|leakage|bias|drain|plate)\s+current\b",
        re.I,
    ),
    re.compile(
        r"\bcurrent[- ](?:limiter|source|mirror|density|loop|flow|transformer|voltage)\b", re.I
    ),
    re.compile(r"\bvoltage[- ]current\b", re.I),
    re.compile(r"\bhttp\s+status\s+codes?\b", re.I),
    re.compile(r"\bstatus\s+(?:code|register|flag|field|column|transition|machine)\b", re.I),
    re.compile(r"\b(?:version\s+control|semantic\s+versioning|multi[- ]version|mvcc)\b", re.I),
    re.compile(
        r"\b(?:in\s+the\s+(?:provided|uploaded|attached)\s+(?:document|pdf|file|table|report))\b",
        re.I,
    ),
    re.compile(
        r"\b(?:according\s+to\s+(?:the\s+)?(?:document|pdf|report|article|video|transcript))\b",
        re.I,
    ),
)

_FRESHNESS_PATTERNS = (
    (
        re.compile(
            r"\b(latest|newest|most\s+recent|recent\s+changes?|up[- ]to[- ]date|right\s+now|today|this\s+(?:week|month|year)|currently)\b",
            re.I,
        ),
        0.75,
        "explicit_freshness",
    ),
    (
        re.compile(
            r"\bwho\s+is\s+(?:the\s+)?(?:current\s+)?(?:ceo|cto|cfo|president|prime\s+minister|chair|founder|owner|leader)\b",
            re.I,
        ),
        0.75,
        "mutable_role",
    ),
    (
        re.compile(
            r"\b(current|live|real[- ]time)\s+(?:price|pricing|cost|rate|stock|share|valuation|version|release|status|outage|score|weather|ceo|policy)\b",
            re.I,
        ),
        0.85,
        "current_mutable_attr",
    ),
    (
        re.compile(
            r"\b(stock\s+price|share\s+price|exchange\s+rate|market\s+cap|interest\s+rate|pricing\s+update|release\s+notes|breaking\s+news)\b",
            re.I,
        ),
        0.80,
        "live_market_or_news",
    ),
    (
        re.compile(
            r"\b(still\s+(?:available|supported|active|deprecated|free|open)|changed\s+since|superseded|replaced\s+by)\b",
            re.I,
        ),
        0.65,
        "status_change",
    ),
)

_HISTORICAL_SCOPE_RE = re.compile(
    r"\b(?:as\s+of\s+(?:the\s+)?(?:19\d{2}|20[0-2]\d)|in\s+(?:the\s+)?(?:19\d{2}|20[0-2]\d)\s+(?:paper|release|report|version|spec|edition|study))\b",
    re.I,
)
_HISTORICAL_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-2]\d)\b")

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "in",
        "on",
        "at",
        "of",
        "to",
        "for",
        "with",
        "by",
        "from",
        "as",
        "that",
        "this",
        "it",
        "its",
        "and",
        "or",
        "be",
        "been",
        "has",
        "have",
        "had",
        "does",
        "do",
        "did",
        "per",
        "about",
        "what",
        "which",
        "who",
    }
)

_NEGATION_RE = re.compile(
    r"\b(not|no|never|neither|none|cannot|can't|won't|isn't|aren't|wasn't|weren't|deprecated|discontinued|without)\b",
    re.I,
)
_NUMBER_UNIT_RE = re.compile(
    r"(?P<prefix>\$|€|£)?\s*(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<unit>%|ms|s|sec|seconds|us|microseconds|gb|mb|kb|tb|mhz|ghz|hz|tokens?|users?|months?|years?|usd|eur|gbp|mg|kg|km|miles?)?",
    re.I,
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

# Curated heuristic registries only; arbitrary docs.*/developer.*/.edu hosts are NOT trusted.
_OFFICIAL_SUFFIXES = (".gov", ".mil")
_REFERENCE_DOMAINS = (
    "wikipedia.org",
    "docs.python.org",
    "developer.mozilla.org",
    "rfc-editor.org",
    "w3.org",
    "ietf.org",
    "arxiv.org",
    "nih.gov",
    "postgresql.org",
    "sqlite.org",
)
_MAJOR_PUBLICATIONS = (
    "reuters.com",
    "apnews.com",
    "bloomberg.com",
    "ft.com",
    "wsj.com",
    "nytimes.com",
    "bbc.com",
    "techcrunch.com",
    "arstechnica.com",
)


def classify_source_authority(
    url: str,
    *,
    configured_official_domains: frozenset[str] | None = None,
) -> SourceAuthority:
    """Heuristic domain authority classifier evaluated strictly against the fetched host."""
    host = (urlparse(url).hostname or "").lower().removeprefix("www.").rstrip(".")
    if not host:
        return SourceAuthority.UNKNOWN
    if configured_official_domains and any(
        host == d or host.endswith(f".{d}") for d in configured_official_domains
    ):
        return SourceAuthority.OFFICIAL
    if any(host.endswith(suffix) for suffix in _OFFICIAL_SUFFIXES):
        return SourceAuthority.OFFICIAL
    if any(host == d or host.endswith(f".{d}") for d in _REFERENCE_DOMAINS):
        return SourceAuthority.REFERENCE
    if any(host == d or host.endswith(f".{d}") for d in _MAJOR_PUBLICATIONS):
        return SourceAuthority.MAJOR_PUBLICATION
    return SourceAuthority.UNKNOWN


def _deterministic_temporal_features(query: str, *, reference_year: int) -> TemporalDecision:
    cleaned = query.strip()
    if not cleaned:
        return TemporalDecision(
            intent=TemporalIntent.STATIC,
            should_search_web=False,
            confidence=1.0,
            reason="Empty query.",
            method="deterministic",
        )

    score = 0.0
    signals: list[str] = []

    if _HISTORICAL_SCOPE_RE.search(cleaned):
        years = [int(y) for y in _HISTORICAL_YEAR_RE.findall(cleaned)]
        if years and max(years) < reference_year:
            return TemporalDecision(
                intent=TemporalIntent.HISTORICAL,
                should_search_web=False,
                confidence=0.82,
                reason=f"Explicitly scoped to historical year {max(years)}.",
                method="deterministic",
                matched_signals=[f"historical_scope:{max(years)}"],
            )

    for pat in _STATIC_TECHNICAL_PATTERNS:
        if pat.search(cleaned):
            score -= 0.60
            signals.append(f"static:{pat.pattern[:28]}")

    for pat, weight, label in _FRESHNESS_PATTERNS:
        if pat.search(cleaned):
            score += weight
            signals.append(label)

    years = [int(y) for y in _HISTORICAL_YEAR_RE.findall(cleaned)]
    if years:
        max_year = max(years)
        if max_year >= reference_year:
            score += 0.60
            signals.append(f"year_current_or_future:{max_year}")
        elif max_year <= reference_year - 2 and not any(
            s in signals for s in ("explicit_freshness", "current_mutable_attr", "status_change")
        ):
            return TemporalDecision(
                intent=TemporalIntent.HISTORICAL,
                should_search_web=False,
                confidence=0.75,
                reason=f"References past year {max_year} without live-freshness phrasing.",
                method="deterministic",
                matched_signals=[*signals, f"historical_year:{max_year}"],
            )

    if score >= 0.55:
        return TemporalDecision(
            intent=TemporalIntent.TEMPORAL,
            should_search_web=True,
            confidence=round(min(0.99, 0.5 + score * 0.4), 2),
            reason="Query asks for mutable, current, or recent external facts.",
            method="deterministic",
            matched_signals=signals,
        )
    if 0.25 <= score < 0.55:
        return TemporalDecision(
            intent=TemporalIntent.AMBIGUOUS,
            should_search_web=False,
            confidence=0.5,
            reason="Weak temporal signal without strong freshness intent.",
            method="deterministic",
            matched_signals=signals,
        )
    return TemporalDecision(
        intent=TemporalIntent.STATIC,
        should_search_web=False,
        confidence=round(min(0.95, 0.7 - score * 0.2), 2),
        reason="Query appears self-contained or technical/static.",
        method="deterministic",
        matched_signals=signals,
    )


async def classify_temporal_intent(
    query: str,
    *,
    classifier_client: LLMProviderClient | None = None,
    reference_year: int | None = None,
) -> TemporalDecision:
    """Classify temporal intent using deterministic features and an optional structured LLM check."""
    year = reference_year if reference_year is not None else datetime.now(UTC).year
    det = _deterministic_temporal_features(query, reference_year=year)

    if classifier_client is None or det.intent != TemporalIntent.AMBIGUOUS:
        return det

    try:
        resp = await classifier_client.complete(
            build_temporal_classifier_messages(query),
            temperature=0.0,
            max_tokens=120,
            json_mode=True,
        )
        parsed = json.loads(resp.text)
        intent_raw = str(parsed.get("intent", "static")).lower().strip()
        should_search = bool(parsed.get("should_search_web", False))
        reason = str(parsed.get("reason", "LLM temporal classification")).strip()
        intent = (
            TemporalIntent(intent_raw)
            if intent_raw in TemporalIntent._value2member_map_
            else TemporalIntent.AMBIGUOUS
        )
        return TemporalDecision(
            intent=intent,
            should_search_web=should_search,
            confidence=0.7,
            reason=reason,
            method=f"llm:{classifier_client.provider.value}:{classifier_client.model}",
            matched_signals=det.matched_signals,
            classifier_token_usage=resp.token_usage,
        )
    except Exception as exc:
        logger.warning(
            "temporal_llm_classifier_failed",
            extra={"fields": {"error": type(exc).__name__}},
        )
        return det


def _extract_quantities(text: str) -> list[tuple[float, str]]:
    """Extract normalized (value, unit_or_currency) pairs excluding 4-digit standalone years."""
    out: list[tuple[float, str]] = []
    for match in _NUMBER_UNIT_RE.finditer(text):
        raw_num = match.group("num").replace(",", "")
        prefix = (match.group("prefix") or "").strip()
        unit = (match.group("unit") or "").strip().lower()
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if not prefix and not unit and 1900 <= val <= 2100 and "." not in raw_num:
            continue
        if unit in ("seconds", "sec"):
            unit = "s"
        elif unit == "microseconds":
            unit = "us"
        elif unit == "usd" or prefix == "$":
            unit = "usd"
        elif unit == "eur" or prefix == "€":
            unit = "eur"
        elif unit == "gbp" or prefix == "£":
            unit = "gbp"
        out.append((val, unit))
    return out


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zA-Z]{2,}", text.lower()) if t not in _STOPWORDS}


def _parse_year(date_str: str | None, text: str) -> str | None:
    if date_str:
        m = _YEAR_RE.search(date_str)
        if m:
            return m.group(1)
    m = _YEAR_RE.search(text)
    return m.group(1) if m else None


def compare_claim_texts(
    *,
    document_claim: str,
    web_claim: str,
    document_date: str | None = None,
    web_date: str | None = None,
) -> ClaimComparison:
    """Compare a document statement and web statement by entity overlap, units, values, and polarity."""
    doc_tokens = _content_tokens(document_claim)
    web_tokens = _content_tokens(web_claim)
    shared = doc_tokens & web_tokens
    union = doc_tokens | web_tokens
    overlap = (len(shared) / len(union)) if union else 0.0
    topic = ", ".join(sorted(shared)[:4]) or "unmatched"

    if len(shared) < 2 or overlap < 0.25:
        return ClaimComparison(
            entity_or_topic=topic,
            document_claim=document_claim,
            web_claim=web_claim,
            document_date=document_date,
            web_date=web_date,
            status=ConflictStatus.UNCERTAIN,
            reason="Insufficient shared entity/topic terms to determine whether claims refer to the same fact.",
        )

    doc_neg = bool(_NEGATION_RE.search(document_claim))
    web_neg = bool(_NEGATION_RE.search(web_claim))
    doc_q = _extract_quantities(document_claim)
    web_q = _extract_quantities(web_claim)

    doc_year = _parse_year(document_date, document_claim)
    web_year = _parse_year(web_date, web_claim)

    doc_by_unit: dict[str, set[float]] = {}
    for val, unit in doc_q:
        doc_by_unit.setdefault(unit, set()).add(val)
    web_by_unit: dict[str, set[float]] = {}
    for val, unit in web_q:
        web_by_unit.setdefault(unit, set()).add(val)

    shared_units = set(doc_by_unit) & set(web_by_unit)
    for unit in sorted(shared_units):
        if doc_by_unit[unit] != web_by_unit[unit]:
            if web_year and doc_year and web_year > doc_year:
                return ClaimComparison(
                    entity_or_topic=topic,
                    document_claim=document_claim,
                    web_claim=web_claim,
                    document_date=document_date or doc_year,
                    web_date=web_date or web_year,
                    status=ConflictStatus.SUPERSEDED,
                    reason=(
                        f"Newer web value ({web_by_unit[unit]} {unit or 'unit'}, {web_year}) "
                        f"differs from older document value ({doc_by_unit[unit]} {unit or 'unit'}, {doc_year})."
                    ),
                )
            return ClaimComparison(
                entity_or_topic=topic,
                document_claim=document_claim,
                web_claim=web_claim,
                document_date=document_date or doc_year,
                web_date=web_date or web_year,
                status=ConflictStatus.CONFLICT,
                reason=(
                    f"Conflicting values for unit '{unit or 'count'}': "
                    f"document={sorted(doc_by_unit[unit])} vs web={sorted(web_by_unit[unit])}."
                ),
            )

    if doc_neg != web_neg:
        return ClaimComparison(
            entity_or_topic=topic,
            document_claim=document_claim,
            web_claim=web_claim,
            document_date=document_date or doc_year,
            web_date=web_date or web_year,
            status=ConflictStatus.CONFLICT,
            reason="Opposite polarity (negation mismatch) on overlapping subject terms.",
        )

    if shared_units and all(doc_by_unit[u] == web_by_unit[u] for u in shared_units):
        return ClaimComparison(
            entity_or_topic=topic,
            document_claim=document_claim,
            web_claim=web_claim,
            document_date=document_date or doc_year,
            web_date=web_date or web_year,
            status=ConflictStatus.CONSISTENT,
            reason="Aligned entity terms, polarity, and numeric values.",
        )

    return ClaimComparison(
        entity_or_topic=topic,
        document_claim=document_claim,
        web_claim=web_claim,
        document_date=document_date or doc_year,
        web_date=web_date or web_year,
        status=ConflictStatus.CONSISTENT if overlap >= 0.45 else ConflictStatus.UNCERTAIN,
        reason="No numeric or polarity conflict detected across overlapping terms.",
    )


@dataclass(frozen=True)
class _WebChunkEntry:
    chunk_index: int
    text: str
    token_count: int
    token_count_approximate: bool
    provenance: Provenance


class WebVerifier:
    """Discovers URLs, fetches full pages safely, chunks with tokenizer, and preserves per-chunk provenance."""

    def __init__(
        self,
        *,
        search_provider: SearchProvider,
        http_client: HTTPFetcher,
        max_candidates: int = 3,
        max_extracted_chars: int = 200_000,
        official_domains: frozenset[str] | None = None,
        token_counter: TokenCounter | None = None,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str | None = None,
    ) -> None:
        self.search_provider = search_provider
        self.http_client = http_client
        self.max_candidates = max_candidates
        self.max_extracted_chars = max_extracted_chars
        self.official_domains = official_domains
        self.token_counter = token_counter
        self.embedding_model = embedding_model
        self.cache_dir = cache_dir
        self._last_chunk_evidence: dict[str, list[_WebChunkEntry]] = {}

    def discover_and_fetch(self, query: str) -> tuple[list[WebSource], list[str]]:
        """Run search discovery with minimized query, fetch full pages safely, and keep per-chunk metadata."""
        warnings: list[str] = []
        search_query = sanitize_search_query(query)
        if not search_query:
            return [], ["Query contained no safe terms for external web search."]
        candidates = self.search_provider.search(search_query, max_results=self.max_candidates)
        if not candidates:
            return [], ["Web search returned no candidate URLs."]

        active_counter: TokenCounter
        if self.token_counter is not None:
            active_counter = self.token_counter
        else:
            active_counter, tok_warn = resolve_token_counter(
                model_name=self.embedding_model,
                cache_dir=self.cache_dir,
                allow_approximate=True,
            )
            if tok_warn is not None:
                warnings.append(tok_warn.message)

        sources: list[WebSource] = []
        for cand in candidates:
            try:
                extracted = extract_webpage(
                    cand.url,
                    http_client=self.http_client,
                    max_extracted_chars=self.max_extracted_chars,
                )
            except (SSRFError, ExtractionFailureError, PayloadTooLargeError) as exc:
                warnings.append(f"Skipped candidate URL '{cand.url}': {exc.message}")
                continue
            warnings.extend(w.message for w in extracted.warnings)
            doc_id = f"web_{extracted.content_hash[:12]}"
            draft_chunks = chunk_document(
                extracted,
                document_id=doc_id,
                document_version_id=extracted.content_hash[:12],
                target_tokens=300,
                max_tokens=450,
                overlap_tokens=40,
                token_counter=active_counter,
                embedding_model=self.embedding_model,
                cache_dir=self.cache_dir,
            )
            if not draft_chunks:
                warnings.append(f"Candidate URL '{cand.url}' yielded no static article text.")
                continue

            bm25 = BM25InvertedIndex.build([d.text for d in draft_chunks])
            top_hits = bm25.search(query, top_k=3)
            chosen_drafts = (
                [draft_chunks[idx] for idx, _score in top_hits] if top_hits else [draft_chunks[0]]
            )
            selected_text = "\n\n".join(d.text for d in chosen_drafts).strip()

            fetched_url = str(extracted.metadata.get("fetched_url") or cand.url)
            final_url = str(
                extracted.metadata.get("final_url") or extracted.canonical_url or cand.url
            )
            canonical = extracted.canonical_url or final_url
            claimed_canonical_raw = extracted.metadata.get("claimed_canonical_url")
            claimed_canonical = str(claimed_canonical_raw) if claimed_canonical_raw else None
            # Authority is always evaluated against the validated fetched host, never a claimed canonical tag.
            authority = classify_source_authority(
                final_url,
                configured_official_domains=self.official_domains,
            )
            src = WebSource(
                url=cand.url,
                canonical_url=canonical,
                fetched_url=fetched_url,
                final_url=final_url,
                claimed_canonical_url=claimed_canonical,
                title=extracted.title or cand.title,
                snippet=cand.snippet,
                content=selected_text,
                published_at=extracted.published_at,
                modified_at=extracted.modified_at,
                fetched_at=extracted.fetched_at or datetime.now(UTC).isoformat(),
                authority=authority,
                content_hash=extracted.content_hash,
                warnings=[w.message for w in extracted.warnings],
            )
            self._last_chunk_evidence[src.content_hash] = [
                _WebChunkEntry(
                    chunk_index=d.chunk_index,
                    text=d.text,
                    token_count=d.token_count,
                    token_count_approximate=active_counter.is_approximate,
                    provenance=d.provenance.model_copy(
                        update={
                            "canonical_url": final_url,
                            "fetched_url": fetched_url,
                            "claimed_canonical_url": claimed_canonical,
                            "web_content_hash": src.content_hash,
                            "authority": authority,
                            "token_count_approximate": active_counter.is_approximate,
                            "extraction_method": "web_fetch",
                        }
                    ),
                )
                for d in chosen_drafts
            ]
            if len(self._last_chunk_evidence) > 64:
                oldest_key = next(iter(self._last_chunk_evidence))
                self._last_chunk_evidence.pop(oldest_key, None)
            sources.append(src)

        authority_rank = {
            SourceAuthority.OFFICIAL: 3,
            SourceAuthority.REFERENCE: 2,
            SourceAuthority.MAJOR_PUBLICATION: 1,
            SourceAuthority.UNKNOWN: 0,
        }
        sources.sort(
            key=lambda s: (authority_rank.get(s.authority, 0), s.published_at or ""),
            reverse=True,
        )
        return sources, warnings

    def to_evidence_items_from_chunks(
        self,
        sources: list[WebSource],
        *,
        start_index: int = 1,
        max_tokens_per_source: int = 900,
    ) -> list[EvidenceItem]:
        """Emit one EvidenceItem per selected web chunk preserving section and offset provenance."""
        items: list[EvidenceItem] = []
        cursor = start_index
        for src in sources:
            chunk_entries = self._last_chunk_evidence.get(src.content_hash)
            if not chunk_entries:
                items.extend(
                    WebVerifier.to_evidence_items(
                        [src], start_index=cursor, max_tokens_per_source=max_tokens_per_source
                    )
                )
                cursor = start_index + len(items)
                continue
            used = 0
            for entry in chunk_entries:
                if used > 0 and used + entry.token_count > max_tokens_per_source:
                    break
                items.append(
                    EvidenceItem(
                        evidence_id=f"E{cursor}",
                        chunk_id=f"webchk_{src.content_hash[:12]}_{entry.chunk_index:03d}",
                        document_id=entry.provenance.document_id,
                        text=entry.text,
                        token_count=entry.token_count,
                        token_count_approximate=entry.token_count_approximate,
                        is_web=True,
                        provenance=entry.provenance,
                    )
                )
                used += entry.token_count
                cursor += 1
        return items

    @staticmethod
    def to_evidence_items(
        sources: list[WebSource],
        *,
        start_index: int = 1,
        max_tokens_per_source: int = 500,
    ) -> list[EvidenceItem]:
        items: list[EvidenceItem] = []
        for offset, src in enumerate(sources):
            ev_id = f"E{start_index + offset}"
            approx_char_limit = max_tokens_per_source * 4
            text = src.content[:approx_char_limit].strip()
            token_count = max(1, len(text.split()))
            prov = Provenance(
                document_id=f"web_{src.content_hash[:12]}",
                document_version_id=src.content_hash[:12],
                source_type=SourceType.WEBPAGE,
                source_label=src.title,
                canonical_url=src.final_url or src.canonical_url,
                fetched_url=src.fetched_url or src.url,
                claimed_canonical_url=src.claimed_canonical_url,
                web_content_hash=src.content_hash,
                token_count_approximate=True,
                page_number=1,
                parser_name="bs4_html",
                parser_version="3.1.0",
                extraction_method="web_fetch",
                published_at=src.published_at,
                modified_at=src.modified_at,
                fetched_at=src.fetched_at,
                authority=src.authority,
                offset_quality="approximate",
            )
            items.append(
                EvidenceItem(
                    evidence_id=ev_id,
                    chunk_id=f"webchk_{src.content_hash[:12]}",
                    document_id=prov.document_id,
                    text=text,
                    token_count=token_count,
                    token_count_approximate=True,
                    is_web=True,
                    provenance=prov,
                )
            )
        return items
