"""Fixed-endpoint async LLM provider clients with pinned custom transport, usage, and finish_reason."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from knowledge_radar.config import PROVIDER_ALLOWLIST, Settings
from knowledge_radar.domain.enums import ProviderId
from knowledge_radar.domain.models import TokenUsage
from knowledge_radar.errors import (
    AuthenticationError,
    AuthorizationError,
    ProviderUnavailableError,
    RateLimitError,
    SSRFError,
)
from knowledge_radar.logging import redact_secrets
from knowledge_radar.web.safe_http import (
    DEFAULT_ALLOWED_PORTS,
    SafeHTTPClient,
    validate_url_and_resolve,
)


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
    """Return (base_url, model, api_key) strictly from server allowlist and BYOK policy."""
    if api_key_override and api_key_override.strip() and not settings.allow_byok:
        raise AuthorizationError(
            "Bring-your-own API key (BYOK) is disabled by server configuration.",
            code="byok_disabled",
        )

    if model_override and model_override.strip():
        requested_model = model_override.strip()
        allowed_models = settings.allowed_models_for(provider)
        if not settings.allow_arbitrary_models and requested_model not in allowed_models:
            raise AuthorizationError(
                f"Model '{requested_model}' is not in the server allowlist for '{provider.value}'.",
                code="model_not_allowed",
            )
    else:
        requested_model = ""

    if provider == ProviderId.CUSTOM:
        base_url = settings.get_provider_base_url(ProviderId.CUSTOM)
        if not base_url:
            raise ProviderUnavailableError("Custom LLM provider is not configured on this server.")
        validate_url_and_resolve(
            base_url,
            block_private=not settings.allow_local_custom_provider,
            require_https=not settings.allow_local_custom_provider,
            allowed_ports=None if settings.allow_local_custom_provider else DEFAULT_ALLOWED_PORTS,
        )
        model = (requested_model or settings.get_provider_model(ProviderId.CUSTOM)).strip()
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
        requested_model or settings.get_provider_model(provider) or endpoint.default_model
    ).strip()
    server_key = settings.get_provider_api_key(provider)
    if api_key_override and api_key_override.strip() and settings.allow_byok:
        api_key = api_key_override.strip()
    else:
        api_key = server_key

    if endpoint.requires_api_key and not api_key:
        raise ProviderUnavailableError(f"Provider '{endpoint.display_name}' requires an API key.")
    return endpoint.base_url.rstrip("/"), model, api_key


class OpenAICompatClient:
    """Async HTTP client for fixed OpenAI-compatible endpoints (IP-pinned for CUSTOM)."""

    def __init__(
        self,
        *,
        provider: ProviderId,
        base_url: str,
        model: str,
        api_key: str,
        timeout_seconds: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
        pinned_http_client: SafeHTTPClient | None = None,
        allow_local_custom: bool = False,
    ) -> None:
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._external_client = http_client
        self._pinned_http_client = pinned_http_client
        self._allow_local_custom = allow_local_custom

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

        status_code: int
        body_text: str
        if self._external_client is not None:
            try:
                resp = await self._external_client.post(url, headers=headers, json=payload)
                status_code = resp.status_code
                body_text = resp.text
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
        elif self.provider == ProviderId.CUSTOM:
            # Pin DNS resolution and connection IP for custom endpoints to prevent rebinding.
            safe_client = self._pinned_http_client or SafeHTTPClient(
                timeout_seconds=self.timeout_seconds,
                max_response_bytes=2_097_152,
                max_redirects=0,
                block_private=not self._allow_local_custom,
                allowed_ports=None if self._allow_local_custom else DEFAULT_ALLOWED_PORTS,
            )
            try:
                pinned_resp = await asyncio.to_thread(
                    safe_client.post_json,
                    url,
                    payload,
                    headers=headers,
                    require_https=not self._allow_local_custom,
                    block_private=not self._allow_local_custom,
                    allowed_ports=None if self._allow_local_custom else DEFAULT_ALLOWED_PORTS,
                )
                status_code = pinned_resp.status_code
                body_text = pinned_resp.body.decode("utf-8", errors="replace")
            except SSRFError as exc:
                raise ProviderUnavailableError(
                    f"Custom provider blocked by SSRF policy: {exc.message}",
                    code="provider_ssrf_blocked",
                ) from exc
        else:
            try:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(self.timeout_seconds),
                    follow_redirects=False,
                ) as client:
                    resp = await client.post(url, headers=headers, json=payload)
                    status_code = resp.status_code
                    body_text = resp.text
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

        if status_code == 401 or status_code == 403:
            raise AuthenticationError(
                f"Provider '{self.provider.value}' rejected credentials (HTTP {status_code}).",
                code="provider_auth_failed",
                status_code=502,
            )
        if status_code == 429:
            raise RateLimitError(
                f"Provider '{self.provider.value}' rate limited the request (HTTP 429).",
                code="provider_rate_limited",
            )
        if status_code >= 500:
            raise ProviderUnavailableError(
                f"Provider '{self.provider.value}' returned HTTP {status_code}.",
                code="provider_server_error",
            )
        if status_code >= 400:
            detail = redact_secrets(body_text[:300])
            raise ProviderUnavailableError(
                f"Provider '{self.provider.value}' returned HTTP {status_code}: {detail}",
                code="provider_request_rejected",
                status_code=502,
            )

        try:
            data = json.loads(body_text)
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
            raw_status_code=status_code,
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
        allow_local_custom=settings.allow_local_custom_provider,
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
