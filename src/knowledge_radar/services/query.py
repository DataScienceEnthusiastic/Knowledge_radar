"""Canonical end-to-end RAG query orchestration used identically by API, UI, and evaluation."""

from __future__ import annotations

import asyncio
import time
import uuid

from knowledge_radar.config import Settings
from knowledge_radar.domain.enums import (
    ClaimStatus,
    ProviderId,
    QueryStatus,
    VerificationMode,
    VerificationPolicy,
    VerificationStatus,
)
from knowledge_radar.domain.models import (
    ClaimComparison,
    EvidenceItem,
    Principal,
    QueryResult,
    RetrievalDiagnostics,
    StageLatenciesMs,
    TemporalDecision,
    TurnRecord,
    VerificationResult,
    WebSource,
)
from knowledge_radar.errors import (
    AuthorizationError,
    ProviderUnavailableError,
    ValidationError,
)
from knowledge_radar.generation.citations import validate_citations
from knowledge_radar.generation.prompts import build_rag_messages, build_revision_messages
from knowledge_radar.generation.providers import LLMProviderClient, build_provider_client
from knowledge_radar.generation.router import LLMRouter
from knowledge_radar.generation.verification import (
    ClaimVerifier,
    LLMClaimVerifier,
    sum_token_usages,
    verify_answer,
)
from knowledge_radar.ingestion.chunking import split_sentences
from knowledge_radar.retrieval.hybrid import HybridRetriever
from knowledge_radar.services.sessions import SessionService, rewrite_followup_query
from knowledge_radar.storage.repositories import DocumentRepository
from knowledge_radar.web.verification import (
    WebVerifier,
    _content_tokens,
    classify_temporal_intent,
    compare_claim_texts,
)


class QueryService:
    """Executes auth-scoped, provenance-preserving hybrid RAG with citations and abstention."""

    def __init__(
        self,
        *,
        settings: Settings,
        document_repo: DocumentRepository,
        retriever: HybridRetriever,
        session_service: SessionService,
        llm_router: LLMRouter,
        web_verifier: WebVerifier | None = None,
        default_llm_client: LLMProviderClient | None = None,
        claim_verifier: ClaimVerifier | None = None,
    ) -> None:
        self.settings = settings
        self.document_repo = document_repo
        self.retriever = retriever
        self.session_service = session_service
        self.llm_router = llm_router
        self.web_verifier = web_verifier
        self.default_llm_client = default_llm_client
        self.claim_verifier = claim_verifier

    def _validate_document_filters(
        self, principal: Principal, document_ids: list[str] | None
    ) -> list[str] | None:
        if document_ids is None:
            return None
        cleaned = [d.strip() for d in document_ids if d and d.strip()]
        if not cleaned:
            return None
        for doc_id in cleaned:
            doc = self.document_repo.get_document(principal.tenant_id, doc_id)
            if doc is None:
                raise AuthorizationError(
                    "One or more requested document IDs are not accessible to this principal."
                )
        return cleaned

    def _build_comparisons(
        self,
        doc_evidence: list[EvidenceItem],
        web_sources: list[WebSource],
    ) -> list[ClaimComparison]:
        if not doc_evidence or not web_sources:
            return []
        comparisons: list[ClaimComparison] = []
        seen_pairs: set[tuple[str, str]] = set()
        for doc_item in doc_evidence[:3]:
            doc_sents = [s for s in split_sentences(doc_item.text) if len(s.strip()) >= 15][:12]
            if not doc_sents:
                doc_sents = [doc_item.text[:240]]
            doc_tok_pairs = [(s, _content_tokens(s)) for s in doc_sents]
            for web_src in web_sources[:3]:
                web_sents = [s for s in split_sentences(web_src.content) if len(s.strip()) >= 15][
                    :12
                ]
                if not web_sents:
                    web_sents = [web_src.content[:240]]
                # Match the highest-overlap sentence pair across the full chunks, not just line 1.
                best_pair: tuple[str, str, int] | None = None
                for d_sent, d_toks in doc_tok_pairs:
                    for w_sent in web_sents:
                        shared_cnt = len(d_toks & _content_tokens(w_sent))
                        if shared_cnt >= 2 and (best_pair is None or shared_cnt > best_pair[2]):
                            best_pair = (d_sent, w_sent, shared_cnt)
                if best_pair is None:
                    continue
                pair_key = (best_pair[0][:100], best_pair[1][:100])
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                comp = compare_claim_texts(
                    document_claim=best_pair[0],
                    web_claim=best_pair[1],
                    document_date=doc_item.provenance.published_at,
                    web_date=web_src.published_at,
                )
                if comp.status.value in ("conflict", "superseded"):
                    comparisons.append(comp)
        return comparisons

    def _build_provider_unavailable_result(
        self,
        *,
        answer: str,
        session_id: str,
        original_query: str,
        rewritten_query: str,
        rewrite_reason: str | None,
        temporal_decision: TemporalDecision,
        evidence: list[EvidenceItem],
        web_comparisons: list[ClaimComparison],
        diagnostics: list[RetrievalDiagnostics],
        verifier_label: str,
        latencies: StageLatenciesMs,
        warnings: list[str],
        provider: ProviderId | None = None,
        model: str | None = None,
    ) -> QueryResult:
        return QueryResult(
            status=QueryStatus.PROVIDER_UNAVAILABLE,
            answer=answer,
            session_id=session_id,
            original_query=original_query,
            rewritten_query=rewritten_query,
            rewrite_reason=rewrite_reason,
            temporal_decision=temporal_decision,
            evidence=evidence,
            citations=[],
            web_comparisons=web_comparisons,
            verification=VerificationResult(
                status=VerificationStatus.NOT_VERIFIED,
                verifier=verifier_label,
            ),
            retrieval_diagnostics=diagnostics if self.settings.enable_diagnostics else [],
            provider=provider,
            model=model,
            latencies_ms=latencies,
            warnings=warnings,
        )

    async def answer(
        self,
        principal: Principal,
        query: str,
        *,
        session_id: str | None = None,
        document_ids: list[str] | None = None,
        provider: ProviderId | None = None,
        model_override: str | None = None,
        api_key_override: str | None = None,
        allow_web_search: bool = True,
        retrieval_strategy: str = "hybrid",
        llm_client_override: LLMProviderClient | None = None,
        apply_threshold: bool = True,
    ) -> QueryResult:
        t_total = time.perf_counter()
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValidationError("Query cannot be empty.")
        if len(cleaned_query) > self.settings.max_query_chars:
            raise ValidationError(
                f"Query exceeds maximum length of {self.settings.max_query_chars} characters."
            )

        # Enforce BYOK and model-allowlist policy upfront before retrieval or any client bypass.
        if api_key_override and api_key_override.strip() and not self.settings.allow_byok:
            raise AuthorizationError(
                "Bring-your-own API key (BYOK) is disabled by server configuration.",
                code="byok_disabled",
            )
        if model_override and model_override.strip() and not self.settings.allow_arbitrary_models:
            target_prov = provider or self.settings.default_provider
            if model_override.strip() not in self.settings.allowed_models_for(target_prov):
                raise AuthorizationError(
                    f"Model '{model_override.strip()}' is not in the server allowlist "
                    f"for '{target_prov.value}'.",
                    code="model_not_allowed",
                )

        latencies = StageLatenciesMs()
        warnings: list[str] = []

        # Offload session/DB lookup and retrieval so the FastAPI event loop stays responsive.
        authorized_docs = await asyncio.to_thread(
            self._validate_document_filters, principal, document_ids
        )
        session = await asyncio.to_thread(self.session_service.get_or_create, principal, session_id)
        _, recent_turns = await asyncio.to_thread(
            self.session_service.get_history,
            principal,
            session.session_id,
            limit=self.settings.history_window_turns,
        )

        rewrite_started = time.perf_counter()
        rewrite = rewrite_followup_query(cleaned_query, recent_turns)
        latencies.query_rewrite = round((time.perf_counter() - rewrite_started) * 1000.0, 3)

        temporal_classifier: LLMProviderClient | None = None
        if self.settings.enable_temporal_llm_classifier:
            temporal_classifier = llm_client_override or self.default_llm_client
            if temporal_classifier is None:
                try:
                    temporal_classifier = build_provider_client(
                        self.settings,
                        provider or self.settings.default_provider,
                        api_key_override=api_key_override,
                        model_override=model_override,
                    )
                except (ProviderUnavailableError, AuthorizationError):
                    temporal_classifier = None

        temporal_started = time.perf_counter()
        temporal_decision = await classify_temporal_intent(
            rewrite.rewritten_query,
            classifier_client=temporal_classifier,
        )
        latencies.temporal_classification = round(
            (time.perf_counter() - temporal_started) * 1000.0, 3
        )

        # Offload CPU/NumPy retrieval so the FastAPI event loop stays responsive.
        retrieval_out = await asyncio.to_thread(
            self.retriever.retrieve,
            tenant_id=principal.tenant_id,
            query=rewrite.rewritten_query,
            document_ids=authorized_docs,
            strategy=retrieval_strategy,
            apply_threshold=apply_threshold,
        )
        latencies.retrieval = retrieval_out.retrieval_latency_ms
        latencies.rerank = retrieval_out.rerank_latency_ms

        web_sources: list[WebSource] = []
        web_evidence: list[EvidenceItem] = []
        if (
            allow_web_search
            and self.settings.web_search_enabled
            and temporal_decision.should_search_web
            and self.web_verifier is not None
        ):
            web_started = time.perf_counter()
            web_sources, web_warnings = await asyncio.to_thread(
                self.web_verifier.discover_and_fetch,
                rewrite.rewritten_query,
            )
            latencies.web_fetch = round((time.perf_counter() - web_started) * 1000.0, 3)
            warnings.extend(web_warnings)
            web_evidence = self.web_verifier.to_evidence_items_from_chunks(
                web_sources,
                start_index=len(retrieval_out.evidence) + 1,
            )

        all_evidence = [*retrieval_out.evidence, *web_evidence]
        web_comparisons = self._build_comparisons(retrieval_out.evidence, web_sources)

        if not all_evidence:
            reason = retrieval_out.abstention_reason or (
                "No sufficiently relevant document or verified web evidence was found."
            )
            abstention_answer = (
                "Insufficient evidence to answer this question reliably. "
                f"Reason: {reason} "
                "Upload relevant source documents or narrow the query to indexed content."
            )
            latencies.total = round((time.perf_counter() - t_total) * 1000.0, 3)
            turn = TurnRecord(
                turn_id=f"trn_{uuid.uuid4().hex[:16]}",
                session_id=session.session_id,
                tenant_id=principal.tenant_id,
                turn_index=self.session_service.next_turn_index(principal, session.session_id),
                original_query=cleaned_query,
                rewritten_query=rewrite.rewritten_query,
                rewrite_reason=rewrite.reason,
                answer=abstention_answer,
                status=QueryStatus.INSUFFICIENT_EVIDENCE,
                verification_status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                latencies_ms=latencies,
            )
            self.session_service.record_turn(turn)
            return QueryResult(
                status=QueryStatus.INSUFFICIENT_EVIDENCE,
                answer=abstention_answer,
                session_id=session.session_id,
                turn_id=turn.turn_id,
                original_query=cleaned_query,
                rewritten_query=rewrite.rewritten_query,
                rewrite_reason=rewrite.reason,
                temporal_decision=temporal_decision,
                evidence=[],
                citations=[],
                web_comparisons=[],
                verification=VerificationResult(
                    status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                    verifier="retrieval_gate",
                ),
                retrieval_diagnostics=[],
                latencies_ms=latencies,
                abstention_reason=reason,
                warnings=warnings,
            )

        primary_client: LLMProviderClient | None = llm_client_override or self.default_llm_client
        if primary_client is None:
            target_provider = provider or self.settings.default_provider
            try:
                primary_client = build_provider_client(
                    self.settings,
                    target_provider,
                    api_key_override=api_key_override,
                    model_override=model_override,
                )
            except ProviderUnavailableError as exc:
                warnings.append(exc.message)
                latencies.total = round((time.perf_counter() - t_total) * 1000.0, 3)
                return self._build_provider_unavailable_result(
                    answer=(
                        f"Evidence was retrieved ({len(all_evidence)} item(s)), "
                        f"but no LLM provider is available to generate an answer: {exc.message}"
                    ),
                    session_id=session.session_id,
                    original_query=cleaned_query,
                    rewritten_query=rewrite.rewritten_query,
                    rewrite_reason=rewrite.reason,
                    temporal_decision=temporal_decision,
                    evidence=all_evidence,
                    web_comparisons=web_comparisons,
                    diagnostics=retrieval_out.diagnostics,
                    verifier_label="provider_unavailable",
                    latencies=latencies,
                    warnings=warnings,
                )

        history_for_prompt = [] if rewrite.topic_changed else recent_turns
        messages = build_rag_messages(
            question=rewrite.rewritten_query,
            evidence=all_evidence,
            history_turns=history_for_prompt,
            history_max_tokens=self.settings.history_max_tokens,
        )
        generation_started = time.perf_counter()
        try:
            llm_response, router_warnings = await self.llm_router.complete(
                primary_client,
                messages,
                max_tokens=self.settings.llm_max_output_tokens,
            )
        except Exception as exc:
            latencies.generation = round((time.perf_counter() - generation_started) * 1000.0, 3)
            latencies.total = round((time.perf_counter() - t_total) * 1000.0, 3)
            error_message = getattr(exc, "message", str(exc))
            warnings.append(error_message)
            return self._build_provider_unavailable_result(
                answer=f"LLM generation failed: {error_message}",
                session_id=session.session_id,
                original_query=cleaned_query,
                rewritten_query=rewrite.rewritten_query,
                rewrite_reason=rewrite.reason,
                temporal_decision=temporal_decision,
                evidence=all_evidence,
                web_comparisons=web_comparisons,
                diagnostics=retrieval_out.diagnostics,
                verifier_label="provider_error",
                latencies=latencies,
                warnings=warnings,
                provider=primary_client.provider,
                model=primary_client.model,
            )
        latencies.generation = round((time.perf_counter() - generation_started) * 1000.0, 3)
        warnings.extend(router_warnings)

        verification_started = time.perf_counter()
        stage_usage = {
            "generation": llm_response.token_usage,
        }
        if temporal_decision.method.startswith("llm:"):
            stage_usage["temporal_classifier"] = temporal_decision.classifier_token_usage

        cleaned_answer, citations, invalid_tokens = validate_citations(
            llm_response.text, all_evidence, strip_invalid=True
        )
        if invalid_tokens:
            warnings.append(
                f"Model emitted invalid citations that were removed: {', '.join(invalid_tokens)}"
            )

        active_verifier: ClaimVerifier | None = self.claim_verifier
        if active_verifier is None and self.settings.verification_mode == VerificationMode.LLM:
            active_verifier = LLMClaimVerifier(primary_client)
            warnings.append(
                "Self-verification bias: claim verifier uses the same provider/model as generator."
            )

        verification = await verify_answer(
            answer_text=llm_response.text,
            evidence=all_evidence,
            verifier=active_verifier,
        )
        if invalid_tokens:
            verification.invalid_citations = list(invalid_tokens)
            verification.status = VerificationStatus.UNVERIFIED_CLAIMS
        policy = self.settings.verification_policy
        verification.policy_applied = policy.value
        flagged_claims = [
            c
            for c in verification.claims
            if c.status in (ClaimStatus.UNSUPPORTED, ClaimStatus.CONTRADICTED)
        ]

        # Strict verification policy: warn (default), revise (1 bounded pass), or abstain.
        first_verif_usage = verification.token_usage
        has_verif_failure = bool(invalid_tokens or flagged_claims)
        if policy == VerificationPolicy.REVISE and has_verif_failure:
            reasons = [*(f"Invalid citation {t}" for t in invalid_tokens)]
            reasons.extend(f"{c.status.value}: {c.reason}" for c in flagged_claims)
            rev_messages = build_revision_messages(
                question=rewrite.rewritten_query,
                draft_answer=cleaned_answer,
                flagged_reasons=reasons,
                evidence=all_evidence,
            )
            try:
                rev_response, rev_warnings = await self.llm_router.complete(
                    primary_client,
                    rev_messages,
                    max_tokens=self.settings.llm_max_output_tokens,
                )
                warnings.extend(rev_warnings)
                stage_usage["revision"] = rev_response.token_usage
                cleaned_answer, citations, invalid_tokens = validate_citations(
                    rev_response.text, all_evidence, strip_invalid=True
                )
                verification = await verify_answer(
                    answer_text=rev_response.text,
                    evidence=all_evidence,
                    verifier=active_verifier,
                )
                if invalid_tokens:
                    verification.invalid_citations = list(invalid_tokens)
                    verification.status = VerificationStatus.UNVERIFIED_CLAIMS
                verification.policy_applied = policy.value
                verification.revised = True
                verification.token_usage = sum_token_usages(
                    [first_verif_usage, verification.token_usage]
                )
                llm_response = rev_response
                flagged_claims = [
                    c
                    for c in verification.claims
                    if c.status in (ClaimStatus.UNSUPPORTED, ClaimStatus.CONTRADICTED)
                ]
            except Exception as exc:
                warnings.append(f"Bounded revision skipped due to provider error: {exc}")

        if active_verifier is not None:
            stage_usage["verification"] = verification.token_usage
        if active_verifier is not None and flagged_claims:
            warnings.append(
                f"Claim verifier flagged {len(flagged_claims)} unsupported/contradicted claim(s)."
            )
        latencies.verification = round((time.perf_counter() - verification_started) * 1000.0, 3)

        status = QueryStatus.ANSWERED
        abstention_reason: str | None = None
        if policy == VerificationPolicy.ABSTAIN and (invalid_tokens or flagged_claims):
            status = QueryStatus.INSUFFICIENT_EVIDENCE
            verification.status = VerificationStatus.INSUFFICIENT_EVIDENCE
            abstention_reason = (
                "Strict verification policy abstained because material claims were unsupported, "
                "contradicted, or cited invalid evidence."
            )
            cleaned_answer = (
                f"Insufficient verified evidence to answer reliably. {abstention_reason}"
            )
        elif llm_response.finish_reason == "length":
            status = QueryStatus.PARTIAL_TRUNCATED
            warnings.append("Model output was truncated (finish_reason='length').")

        total_usage = sum_token_usages(list(stage_usage.values()))
        latencies.total = round((time.perf_counter() - t_total) * 1000.0, 3)
        turn = TurnRecord(
            turn_id=f"trn_{uuid.uuid4().hex[:16]}",
            session_id=session.session_id,
            tenant_id=principal.tenant_id,
            turn_index=self.session_service.next_turn_index(principal, session.session_id),
            original_query=cleaned_query,
            rewritten_query=rewrite.rewritten_query,
            rewrite_reason=rewrite.reason,
            answer=cleaned_answer,
            status=status,
            evidence_ids=[e.evidence_id for e in all_evidence],
            citations=citations,
            provider=llm_response.provider,
            model=llm_response.model,
            finish_reason=llm_response.finish_reason,
            verification_status=verification.status,
            token_usage=total_usage,
            latencies_ms=latencies,
        )
        self.session_service.record_turn(turn)

        return QueryResult(
            status=status,
            answer=cleaned_answer,
            session_id=session.session_id,
            turn_id=turn.turn_id,
            original_query=cleaned_query,
            rewritten_query=rewrite.rewritten_query,
            rewrite_reason=rewrite.reason,
            temporal_decision=temporal_decision,
            citations=citations,
            evidence=all_evidence,
            web_comparisons=web_comparisons,
            verification=verification,
            retrieval_diagnostics=(
                retrieval_out.diagnostics if self.settings.enable_diagnostics else []
            ),
            provider=llm_response.provider,
            model=llm_response.model,
            finish_reason=llm_response.finish_reason,
            token_usage=total_usage,
            stage_token_usage=stage_usage,
            latencies_ms=latencies,
            abstention_reason=abstention_reason,
            warnings=warnings,
        )
