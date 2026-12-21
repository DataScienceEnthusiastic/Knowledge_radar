"""Session management with bounded SQLite history and structured topic-aware query rewriting."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from knowledge_radar.config import Settings
from knowledge_radar.domain.models import Principal, SessionRecord, TurnRecord
from knowledge_radar.errors import AuthorizationError, NotFoundError
from knowledge_radar.storage.repositories import SessionRepository

_PRONOUN_REF_RE = re.compile(
    r"\b(its|it|their|they|them|this|that|these|those|he|she|his|her|former|latter|same|above|previous|earlier)\b",
    re.I,
)
_POSSESSIVE_PRONOUN_RE = re.compile(r"\b(its|their|his|her)\b", re.I)
_SUBJECT_PRONOUN_RE = re.compile(r"\b(it|they|them|this|that)\b", re.I)
_CONTINUATION_RE = re.compile(
    r"^\s*(?:and|also|what\s+about|how\s+about|why\s+is\s+that|can\s+you\s+elaborate|tell\s+me\s+more|compare\s+(?:it\s+)?with|versus|vs\.?)\b",
    re.I,
)
_RETURN_CUE_RE = re.compile(
    r"\b(?:back\s+to|returning\s+to|earlier\s+about|regarding)\s+([A-Za-z0-9._-]+(?:\s+[A-Z][A-Za-z0-9._-]+)?)",
    re.I,
)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_IDENTIFIER_RE = re.compile(r"\b(?:CVE-\d{4}-\d+|[A-Z]{2,}-\d+[A-Z0-9-]*|v?\d+\.\d+(?:\.\d+)?)\b")
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "what",
        "how",
        "why",
        "when",
        "where",
        "who",
        "which",
        "in",
        "on",
        "of",
        "to",
        "for",
        "with",
        "by",
        "about",
        "and",
        "or",
        "tell",
        "me",
        "explain",
        "describe",
        "give",
        "does",
        "do",
        "did",
        "can",
        "could",
        "compare",
        "between",
        "from",
        "into",
        "over",
        "under",
        "back",
        "also",
        "more",
        "revenue",
        "profit",
        "margins",
        "price",
        "pricing",
        "cost",
        "latency",
        "overview",
        "details",
        "history",
        "status",
    }
)


def _content_terms(text: str) -> set[str]:
    cleaned = _TAG_STRIP_RE.sub(" ", text)
    return {
        t
        for t in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", cleaned.lower())
        if len(t) > 1 and t not in _STOPWORDS and not t.isdigit()
    }


def _extract_entities(text: str) -> list[str]:
    """Extract likely topic/entity phrases from a prior user query (never assistant claims)."""
    cleaned = _TAG_STRIP_RE.sub(" ", text).strip()
    entities: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        item = val.strip(" ,.;:?!\"'")
        low = item.lower()
        if not item or len(item) < 2 or low in _STOPWORDS or low in seen:
            return
        seen.add(low)
        entities.append(item)

    for ident in _IDENTIFIER_RE.findall(cleaned):
        _add(ident)

    # Proper-noun phrases starting after word boundaries (skip leading interrogative words).
    for match in re.finditer(r"\b([A-Z][A-Za-z0-9._-]*(?:\s+[A-Z][A-Za-z0-9._-]*)*)\b", cleaned):
        phrase = match.group(1)
        first_word = phrase.split()[0].lower()
        if first_word in _STOPWORDS:
            remainder = " ".join(phrase.split()[1:])
            if remainder:
                _add(remainder)
        else:
            _add(phrase)

    if not entities:
        for term in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", cleaned):
            if term.lower() not in _STOPWORDS and len(term) > 2 and not term.isdigit():
                _add(term)
                if len(entities) >= 2:
                    break
    return entities[:4]


@dataclass(frozen=True)
class RewriteResult:
    rewritten_query: str
    reason: str
    topic_changed: bool
    referenced_entities: list[str] = field(default_factory=list)
    confidence: float = 1.0
    method: str = "deterministic_entity"


def rewrite_followup_query(query: str, recent_turns: list[TurnRecord]) -> RewriteResult:
    """Resolve pronoun, ellipsis, comparison, and return-to-topic follow-ups cleanly.

    Uses prior user questions only so unverified assistant text never leaks into retrieval queries.
    """
    cleaned = query.strip()
    if not recent_turns:
        return RewriteResult(
            rewritten_query=cleaned,
            reason="first_turn",
            topic_changed=False,
            confidence=1.0,
        )

    # Check explicit return-to-earlier-topic cue first.
    return_match = _RETURN_CUE_RE.search(cleaned)
    if return_match:
        target = return_match.group(1).strip().lower()
        for turn in reversed(recent_turns):
            entities = _extract_entities(turn.original_query)
            if any(target in e.lower() or e.lower() in target for e in entities):
                return RewriteResult(
                    rewritten_query=cleaned,
                    reason="return_to_earlier_topic",
                    topic_changed=False,
                    referenced_entities=entities[:2],
                    confidence=0.85,
                )

    last_turn = recent_turns[-1]
    has_pronoun = bool(_PRONOUN_REF_RE.search(cleaned))
    is_continuation = bool(_CONTINUATION_RE.search(cleaned))
    curr_terms = _content_terms(cleaned)
    prev_terms = _content_terms(last_turn.original_query)
    shared = curr_terms & prev_terms

    # Topic switch: distinct terms without reference or continuation cues.
    if not has_pronoun and not is_continuation:
        return RewriteResult(
            rewritten_query=cleaned,
            reason="standalone_or_topic_change",
            topic_changed=bool(curr_terms and not shared),
            confidence=0.9,
        )

    if shared:
        return RewriteResult(
            rewritten_query=cleaned,
            reason="already_grounded_in_topic",
            topic_changed=False,
            referenced_entities=sorted(shared)[:4],
            confidence=0.95,
        )

    prior_entities = _extract_entities(last_turn.original_query)
    if not prior_entities:
        return RewriteResult(
            rewritten_query=cleaned,
            reason="no_prior_entities",
            topic_changed=False,
            confidence=0.4,
        )

    primary_entity = prior_entities[0]
    if _POSSESSIVE_PRONOUN_RE.search(cleaned):
        possessive = f"{primary_entity}'" if primary_entity.endswith("s") else f"{primary_entity}'s"
        rewritten = _POSSESSIVE_PRONOUN_RE.sub(possessive, cleaned, count=1)
        return RewriteResult(
            rewritten_query=rewritten,
            reason="possessive_pronoun_resolved",
            topic_changed=False,
            referenced_entities=[primary_entity],
            confidence=0.82,
        )

    if re.match(r"^\s*compare\s+(?:it\s+)?with\s+", cleaned, re.I):
        rhs = re.sub(r"^\s*compare\s+(?:it\s+)?with\s+", "", cleaned, flags=re.I).strip(" ?.")
        rewritten = f"Compare {primary_entity} with {rhs}"
        return RewriteResult(
            rewritten_query=rewritten,
            reason="comparison_followup_resolved",
            topic_changed=False,
            referenced_entities=[primary_entity],
            confidence=0.85,
        )

    if _SUBJECT_PRONOUN_RE.search(cleaned):
        rewritten = _SUBJECT_PRONOUN_RE.sub(primary_entity, cleaned, count=1)
        return RewriteResult(
            rewritten_query=rewritten,
            reason="pronoun_resolved",
            topic_changed=False,
            referenced_entities=[primary_entity],
            confidence=0.8,
        )

    if is_continuation:
        stripped_cue = re.sub(
            r"^\s*(?:and|also|what\s+about|how\s+about|tell\s+me\s+more(?:\s+about)?)\s*",
            "",
            cleaned,
            flags=re.I,
        ).strip(" ?.")
        rewritten = f"{primary_entity} {stripped_cue}".strip()
        return RewriteResult(
            rewritten_query=rewritten,
            reason="ellipsis_followup_resolved",
            topic_changed=False,
            referenced_entities=[primary_entity],
            confidence=0.78,
        )

    return RewriteResult(
        rewritten_query=f"{primary_entity} {cleaned}",
        reason="entity_context_resolved",
        topic_changed=False,
        referenced_entities=[primary_entity],
        confidence=0.65,
    )


class SessionService:
    """Tenant-scoped persistent conversation sessions."""

    def __init__(self, settings: Settings, repo: SessionRepository) -> None:
        self.settings = settings
        self.repo = repo

    def get_or_create(self, principal: Principal, session_id: str | None = None) -> SessionRecord:
        sid = (
            session_id.strip()
            if session_id and session_id.strip()
            else f"sess_{uuid.uuid4().hex[:12]}"
        )
        return self.repo.create_or_get_session(principal.tenant_id, principal.principal_id, sid)

    def get_history(
        self,
        principal: Principal,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> tuple[SessionRecord, list[TurnRecord]]:
        session = self.repo.get_session(principal.tenant_id, session_id)
        if session is None:
            raise NotFoundError("Session not found.")
        if session.tenant_id != principal.tenant_id:
            raise AuthorizationError("Access denied for this session.")
        turns = self.repo.get_turns(principal.tenant_id, session_id, limit=limit)
        return session, turns

    def delete_session(self, principal: Principal, session_id: str) -> bool:
        deleted = self.repo.delete_session(principal.tenant_id, session_id)
        if not deleted:
            raise NotFoundError("Session not found.")
        return True

    def record_turn(self, turn: TurnRecord) -> SessionRecord:
        return self.repo.append_turn(
            turn,
            max_turns=self.settings.session_max_turns,
            max_history_chars=self.settings.session_max_history_chars,
        )

    def next_turn_index(self, principal: Principal, session_id: str) -> int:
        return self.repo.next_turn_index(principal.tenant_id, session_id)
