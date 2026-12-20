"""Generation, prompts, routing, citations, and verification."""

from knowledge_radar.generation.citations import (
    extract_cited_ids,
    extract_legacy_invalid_citations,
    validate_citations,
)
from knowledge_radar.generation.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_rag_messages
from knowledge_radar.generation.providers import (
    LLMProviderClient,
    LLMResponse,
    OpenAICompatClient,
    build_provider_client,
    list_provider_statuses,
    resolve_provider_endpoint,
)
from knowledge_radar.generation.router import LLMRouter, ProviderCircuitBreaker
from knowledge_radar.generation.verification import (
    ClaimVerifier,
    LLMClaimVerifier,
    extract_claims,
    verify_answer,
)

__all__ = [
    "ClaimVerifier",
    "LLMClaimVerifier",
    "LLMProviderClient",
    "LLMResponse",
    "LLMRouter",
    "OpenAICompatClient",
    "PROMPT_VERSION",
    "ProviderCircuitBreaker",
    "SYSTEM_PROMPT",
    "build_provider_client",
    "build_rag_messages",
    "extract_cited_ids",
    "extract_claims",
    "extract_legacy_invalid_citations",
    "list_provider_statuses",
    "resolve_provider_endpoint",
    "validate_citations",
    "verify_answer",
]
