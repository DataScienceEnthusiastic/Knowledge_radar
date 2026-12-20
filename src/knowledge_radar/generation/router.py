"""Async LLM router with transient retries, exponential backoff with jitter, and circuit breaker."""

from __future__ import annotations

import asyncio
import random
import threading
import time
from dataclasses import dataclass

from knowledge_radar.domain.enums import ProviderId
from knowledge_radar.errors import (
    AuthenticationError,
    CircuitOpenError,
    ProviderUnavailableError,
    RateLimitError,
)
from knowledge_radar.generation.providers import LLMProviderClient, LLMResponse
from knowledge_radar.logging import get_logger

logger = get_logger("llm_router")


@dataclass
class _CircuitState:
    consecutive_failures: int = 0
    opened_at: float | None = None


class ProviderCircuitBreaker:
    """Thread-safe per-provider circuit breaker preventing cascading hangs on dead providers."""

    def __init__(self, *, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._states: dict[ProviderId, _CircuitState] = {}
        self._lock = threading.Lock()

    def allow_request(self, provider: ProviderId) -> bool:
        with self._lock:
            state = self._states.get(provider)
            if state is None or state.opened_at is None:
                return True
            if (time.monotonic() - state.opened_at) >= self.cooldown_seconds:
                # Half-open probe allowed.
                state.opened_at = None
                state.consecutive_failures = max(0, self.failure_threshold - 1)
                return True
            return False

    def record_success(self, provider: ProviderId) -> None:
        with self._lock:
            self._states[provider] = _CircuitState()

    def record_failure(self, provider: ProviderId) -> None:
        with self._lock:
            state = self._states.setdefault(provider, _CircuitState())
            state.consecutive_failures += 1
            if state.consecutive_failures >= self.failure_threshold:
                state.opened_at = time.monotonic()


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, RateLimitError):
        return True
    if isinstance(exc, ProviderUnavailableError):
        return exc.code in ("provider_timeout", "provider_unreachable", "provider_server_error")
    return False


class LLMRouter:
    """Calls a primary LLM client with bounded retries and optional explicit fallback."""

    def __init__(
        self,
        *,
        max_retries: int = 2,
        base_delay_seconds: float = 0.25,
        circuit_breaker: ProviderCircuitBreaker | None = None,
    ) -> None:
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self.circuit_breaker = circuit_breaker or ProviderCircuitBreaker()

    async def complete(
        self,
        primary: LLMProviderClient,
        messages: list[dict[str, str]],
        *,
        fallbacks: list[LLMProviderClient] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> tuple[LLMResponse, list[str]]:
        """Execute completion and return (response, explicit_warnings)."""
        clients = [primary, *(fallbacks or [])]
        warnings: list[str] = []
        last_error: Exception | None = None

        for idx, client in enumerate(clients):
            if not self.circuit_breaker.allow_request(client.provider):
                err = CircuitOpenError(
                    f"Circuit breaker is open for provider '{client.provider.value}'."
                )
                last_error = err
                warnings.append(err.message)
                continue

            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.complete(
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        json_mode=json_mode,
                    )
                    self.circuit_breaker.record_success(client.provider)
                    if idx > 0:
                        warnings.append(
                            f"Primary provider '{primary.provider.value}' failed; "
                            f"explicit fallback '{client.provider.value}' ({response.model}) answered."
                        )
                    return response, warnings
                except AuthenticationError as exc:
                    last_error = exc
                    logger.warning(
                        "provider_auth_error",
                        extra={"fields": {"provider": client.provider.value}},
                    )
                    break
                except (RateLimitError, ProviderUnavailableError) as exc:
                    last_error = exc
                    self.circuit_breaker.record_failure(client.provider)
                    if _is_transient(exc) and attempt < self.max_retries:
                        delay = self.base_delay_seconds * (2**attempt)
                        jitter = random.uniform(0.0, delay * 0.5)
                        await asyncio.sleep(delay + jitter)
                        continue
                    warnings.append(f"{client.provider.value}: {exc.message}")
                    break

        if isinstance(last_error, (AuthenticationError, RateLimitError, CircuitOpenError)):
            raise last_error
        if isinstance(last_error, ProviderUnavailableError):
            raise last_error
        raise ProviderUnavailableError("No configured LLM provider could complete the request.")
