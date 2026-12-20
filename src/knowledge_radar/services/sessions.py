"""Session management with bounded SQLite history and topic-change-aware query rewriting."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from knowledge_radar.config import Settings
from knowledge_radar.domain.models import Principal, SessionRecord, TurnRecord
from knowledge_radar.errors import AuthorizationError, NotFoundError
from knowledge_radar.storage.repositories import SessionRepository

_PRONOUN_REF_RE = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|he|she|his|her|former|latter|same|above|previous|earlier)\b",
    re.I,
)
_CONTINUATION_RE = re.compile(
    r"^\s*(?:and|also|what\s+about|how\s+about|why\s+is\s+that|can\s+you\s+elaborate|tell\s+me\s+more|compare\s+with)\b",
    re.I,
)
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
    }
)


def _content_terms(text: str) -> set[str]:
    return {
        t for t in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(t) > 1 and t not in _STOPWORDS
    }


@dataclass(frozen=True)
class RewriteResult:
    rewritten_query: str
    reason: str
    topic_changed: bool


def rewrite_followup_query(query: str, recent_turns: list[TurnRecord]) -> RewriteResult:
    """Resolve explicit follow-ups without polluting standalone topic-change queries."""
    cleaned = query.strip()
    if not recent_turns:
        return RewriteResult(rewritten_query=cleaned, reason="first_turn", topic_changed=False)

    last_turn = recent_turns[-1]
    has_pronoun = bool(_PRONOUN_REF_RE.search(cleaned))
    is_continuation = bool(_CONTINUATION_RE.search(cleaned))
    curr_terms = _content_terms(cleaned)
    prev_terms = _content_terms(last_turn.original_query)
    shared = curr_terms & prev_terms

    # Topic change: user introduces distinct named/content terms without pronouns or continuation cues.
    if not has_pronoun and not is_continuation:
        return RewriteResult(
            rewritten_query=cleaned,
            reason="standalone_or_topic_change",
            topic_changed=bool(curr_terms and not shared),
        )

    if shared:
        return RewriteResult(
            rewritten_query=cleaned,
            reason="already_grounded_in_topic",
            topic_changed=False,
        )

    prior_subject = (
        " ".join(sorted(prev_terms)[:8]) if prev_terms else last_turn.original_query[:80]
    )
    if not prior_subject:
        return RewriteResult(
            rewritten_query=cleaned,
            reason="no_prior_subject_terms",
            topic_changed=False,
        )

    rewritten = f"{cleaned} (referring to: {last_turn.original_query.strip().rstrip('?.!')})"
    return RewriteResult(
        rewritten_query=rewritten,
        reason="anaphora_or_continuation_resolved",
        topic_changed=False,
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
