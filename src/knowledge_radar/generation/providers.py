"""Fixed-endpoint async LLM provider clients with real token usage and finish_reason handling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from knowledge_radar.config import PROVIDER_ALLOWLIST, Settings
from knowledge_radar.domain.enums import ProviderId
from knowledge_radar.domain.models import TokenUsage
from knowledge_radar.errors import (
    AuthenticationError,
    ProviderUnavailableError,
    RateLimitError,
    SSRFError,
)
from knowledge_radar.logging import redact_secrets
from knowledge_radar.web.safe_http import validate_url_and_resolve


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: ProviderId
    model: str
    finish_reason: str | None
    token_usage: TokenUsage
    raw_status_code: int = 200


class LLMProviderClient(Protocol):
    provider: ProviderId
    model: str

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse: ...


def resolve_provider_endpoint(
    settings: Settings,
    provider: ProviderId,
    *,
    api_key_override: str | None = None,
    model_override: str | None = None,
) -> tuple[str, str, str]:
    """Return (base_url, model, api_key) strictly from server allowlist configuration."""
    if provider == ProviderId.CUSTOM:
        base_url = settings.get_provider_base_url(ProviderId.CUSTOM)
        if not base_url:
            raise ProviderUnavailableError("Custom LLM provider is not configured on this server.")
        validate_url_and_resolve(base_url, block_private=True, require_https=True)
        model = (model_override or settings.get_provider_model(ProviderId.CUSTOM)).strip()
        api_key = settings.get_provider_api_key(ProviderId.CUSTOM)
        if not model:
            raise ProviderUnavailableError("Custom LLM model is not configured.")
        return base_url.rstrip("/"), model, api_key

    endpoint = PROVIDER_ALLOWLIST.get(provider)
    if endpoint is None:
        raise ProviderUnavailableError(f"Unsupported LLM provider '{provider}'.")
    if provider == ProviderId.OLLAMA and not settings.ollama_enabled:
        raise ProviderUnavailableError("Local Ollama provider is disabled on this server.")

    model = (
        model_override or settings.get_provider_model(provider) or endpoint.default_model
    ).strip()
    server_key = settings.get_provider_api_key(provider)
    if api_key_override and settings.allow_byok and api_key_override.strip():
        api_key = api_key_override.strip()
    else:
        api_key = server_key

    if endpoint.requires_api_key and not api_key:
        raise ProviderUnavailableError(f"Provider '{endpoint.display_name}' requires an API key.")
    return endpoint.base_url.rstrip("/"), model, api_key


class OpenAICompatClient:
    """Async HTTP client for fixed OpenAI-compatible chat completion endpoints."""

    def __init__(
        self,
        *,
        provider: ProviderId,
        base_url: str,
        model: str,
        api_key: str,
        timeout_seconds: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._external_client = http_client

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        elif self.provider == ProviderId.OLLAMA:
            headers["Authorization"] = "Bearer ollama"

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        async def _send(client: httpx.AsyncClient) -> httpx.Response:
            return await client.post(url, headers=headers, json=payload)

        try:
            if self._external_client is not None:
                resp = await _send(self._external_client)
            else:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(self.timeout_seconds),
                    follow_redirects=False,
                ) as client:
                    resp = await _send(client)
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError(
                f"Provider '{self.provider.value}' timed out.",
                code="provider_timeout",
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise ProviderUnavailableError(
                f"Provider '{self.provider.value}' is unreachable.",
                code="provider_unreachable",
            ) from exc

        if resp.status_code == 401 or resp.status_code == 403:
            raise AuthenticationError(
                f"Provider '{self.provider.value}' rejected credentials (HTTP {resp.status_code}).",
                code="provider_auth_failed",
                status_code=502,
            )
        if resp.status_code == 429:
            raise RateLimitError(
                f"Provider '{self.provider.value}' rate limited the request (HTTP 429).",
                code="provider_rate_limited",
            )
        if resp.status_code >= 500:
            raise ProviderUnavailableError(
                f"Provider '{self.provider.value}' returned HTTP {resp.status_code}.",
                code="provider_server_error",
            )
        if resp.status_code >= 400:
            detail = redact_secrets(resp.text[:300])
            raise ProviderUnavailableError(
                f"Provider '{self.provider.value}' returned HTTP {resp.status_code}: {detail}",
                code="provider_request_rejected",
                status_code=502,
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderUnavailableError(
                f"Provider '{self.provider.value}' returned invalid JSON."
            ) from exc

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise ProviderUnavailableError(
                f"Provider '{self.provider.value}' returned no completion choices."
            )
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content")
        if content is None:
            raise ProviderUnavailableError(
                f"Provider '{self.provider.value}' returned empty message content."
            )
        finish_reason = choice.get("finish_reason")
        usage_raw = data.get("usage")
        if isinstance(usage_raw, dict):
            p_tok = usage_raw.get("prompt_tokens")
            c_tok = usage_raw.get("completion_tokens")
            t_tok = usage_raw.get("total_tokens")
            token_usage = TokenUsage(
                prompt_tokens=int(p_tok) if isinstance(p_tok, int) else None,
                completion_tokens=int(c_tok) if isinstance(c_tok, int) else None,
                total_tokens=int(t_tok) if isinstance(t_tok, int) else None,
            )
        else:
            # Never fabricate token counts from word counts.
            token_usage = TokenUsage(prompt_tokens=None, completion_tokens=None, total_tokens=None)

        return LLMResponse(
            text=str(content),
            provider=self.provider,
            model=str(data.get("model") or self.model),
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            token_usage=token_usage,
            raw_status_code=resp.status_code,
        )


def build_provider_client(
    settings: Settings,
    provider: ProviderId,
    *,
    api_key_override: str | None = None,
    model_override: str | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> OpenAICompatClient:
    try:
        base_url, model, api_key = resolve_provider_endpoint(
            settings,
            provider,
            api_key_override=api_key_override,
            model_override=model_override,
        )
    except SSRFError as exc:
        raise ProviderUnavailableError(f"Provider endpoint blocked by SSRF policy: {exc}") from exc
    return OpenAICompatClient(
        provider=provider,
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        http_client=http_client,
    )


async def list_provider_statuses(settings: Settings) -> list[dict[str, Any]]:
    """Return non-secret availability status for all fixed providers."""
    statuses: list[dict[str, Any]] = []
    for provider_id, endpoint in PROVIDER_ALLOWLIST.items():
        if provider_id == ProviderId.OLLAMA:
            reachable = False
            if settings.ollama_enabled:
                host = endpoint.base_url.rsplit("/v1", 1)[0]
                try:
                    async with httpx.AsyncClient(timeout=1.0) as client:
                        resp = await client.get(f"{host}/api/tags")
                        reachable = resp.status_code == 200
                except httpx.HTTPError:
                    reachable = False
            statuses.append(
                {
                    "provider": provider_id.value,
                    "display_name": endpoint.display_name,
                    "default_model": settings.get_provider_model(provider_id),
                    "configured": settings.ollama_enabled and reachable,
                    "requires_api_key": False,
                    "available": settings.ollama_enabled and reachable,
                }
            )
            continue

        has_key = bool(settings.get_provider_api_key(provider_id))
        statuses.append(
            {
                "provider": provider_id.value,
                "display_name": endpoint.display_name,
                "default_model": settings.get_provider_model(provider_id),
                "configured": has_key,
                "requires_api_key": endpoint.requires_api_key,
                "available": has_key,
            }
        )
    return statuses
