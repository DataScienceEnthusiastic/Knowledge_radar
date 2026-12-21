"""Typed application settings, fixed provider allowlist, and shared pipeline configuration."""

from __future__ import annotations

import hashlib
import ipaddress
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from knowledge_radar.domain.enums import AuthMode, ProviderId, VerificationMode, VerificationPolicy

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})


@dataclass(frozen=True)
class ProviderEndpoint:
    provider: ProviderId
    display_name: str
    base_url: str
    default_model: str
    requires_api_key: bool
    api_style: str = "openai_compat"


PROVIDER_ALLOWLIST: dict[ProviderId, ProviderEndpoint] = {
    ProviderId.GEMINI: ProviderEndpoint(
        provider=ProviderId.GEMINI,
        display_name="Google Gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        default_model="gemini-2.0-flash",
        requires_api_key=True,
    ),
    ProviderId.OPENROUTER: ProviderEndpoint(
        provider=ProviderId.OPENROUTER,
        display_name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        default_model="meta-llama/llama-3.3-70b-instruct:free",
        requires_api_key=True,
    ),
    ProviderId.NVIDIA: ProviderEndpoint(
        provider=ProviderId.NVIDIA,
        display_name="NVIDIA NIM",
        base_url="https://integrate.api.nvidia.com/v1",
        default_model="meta/llama-3.3-70b-instruct",
        requires_api_key=True,
    ),
    ProviderId.OLLAMA: ProviderEndpoint(
        provider=ProviderId.OLLAMA,
        display_name="Local Ollama",
        base_url="http://127.0.0.1:11434/v1",
        default_model="qwen2.5-coder:3b",
        requires_api_key=False,
    ),
}


def is_loopback_host(host: str) -> bool:
    cleaned = host.strip().lower().strip("[]")
    if cleaned in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="KR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime & security
    env: str = "local"
    auth_mode: AuthMode = AuthMode.LOCAL
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    api_keys_json: str = "[]"
    csrf_secret: SecretStr = SecretStr("")
    allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://127.0.0.1:8501",
            "http://localhost:8501",
        ]
    )
    trusted_hosts: list[str] = Field(
        default_factory=lambda: ["127.0.0.1", "localhost", "testserver"]
    )
    # Fail closed: BYOK and arbitrary model overrides require explicit opt-in.
    allow_byok: bool = False
    allow_arbitrary_models: bool = False
    allow_local_custom_provider: bool = False
    allow_nonstandard_web_ports: bool = False
    model_allowlist: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "gemini": ["gemini-2.0-flash", "gemini-2.5-flash", "gemini-2.5-pro"],
            "openrouter": [
                "meta-llama/llama-3.3-70b-instruct:free",
                "google/gemma-2-9b-it:free",
            ],
            "nvidia": ["meta/llama-3.3-70b-instruct"],
            "ollama": ["qwen2.5-coder:3b", "llama3.2:3b", "mistral:7b"],
            "custom": [],
        }
    )

    # Storage
    data_dir: Path = Path("data")
    database_path: Path = Path("data/knowledge_radar.db")

    # Embeddings & retrieval (shared by production and evaluation)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_version: str = "fastembed-1"
    embedding_cache_dir: str | None = None
    # Optional JSON mapping of filename -> expected SHA-256 hex digest for cached model verification.
    embedding_checksums_json: str = "{}"
    reranker_enabled: bool = False
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_candidate_k: int = Field(default=15, ge=1, le=100)

    chunk_target_tokens: int = Field(default=550, ge=64, le=2000)
    chunk_max_tokens: int = Field(default=700, ge=64, le=2048)
    chunk_overlap_tokens: int = Field(default=80, ge=0, le=512)

    rrf_k: int = Field(default=60, ge=1, le=500)
    candidate_pool_k: int = Field(default=20, ge=1, le=200)
    max_evidence_chunks: int = Field(default=8, ge=1, le=30)
    max_chunks_per_source: int = Field(default=3, ge=1, le=20)
    max_evidence_tokens: int = Field(default=3200, ge=200, le=32000)
    near_dup_jaccard_threshold: float = Field(default=0.92, ge=0.5, le=1.0)
    min_rrf_threshold: float = Field(default=0.015, ge=0.0, le=1.0)
    min_dense_score: float = Field(default=0.58, ge=-1.0, le=1.0)
    min_bm25_score: float = Field(default=5.0, ge=0.0, le=100.0)

    # Upload & parser limits
    max_upload_bytes: int = Field(default=26_214_400, ge=1024)
    max_pdf_pages: int = Field(default=200, ge=1, le=2000)
    max_image_pixels: int = Field(default=25_000_000, ge=10_000)
    max_extracted_chars: int = Field(default=2_000_000, ge=1000)
    max_chunks_per_document: int = Field(default=2000, ge=1)
    max_tenant_documents: int = Field(default=500, ge=1)
    max_tenant_chunks: int = Field(default=20_000, ge=1)
    ingestion_timeout_seconds: float = Field(default=60.0, ge=1.0, le=600.0)
    ingestion_workers: int = Field(default=2, ge=1, le=16)
    ingestion_queue_size: int = Field(default=16, ge=1, le=512)
    ocr_languages: str = "eng"
    ocr_scanned_text_threshold: int = Field(default=60, ge=0, le=2000)
    ocr_image_area_ratio_threshold: float = Field(default=0.35, ge=0.05, le=1.0)
    ocr_dpi: int = Field(default=200, ge=72, le=400)
    youtube_languages: list[str] = Field(default_factory=lambda: ["en", "en-US", "en-GB"])

    # LLM providers
    default_provider: ProviderId = ProviderId.GEMINI
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-2.0-flash"
    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    nvidia_api_key: SecretStr = SecretStr("")
    nvidia_model: str = "meta/llama-3.3-70b-instruct"
    ollama_model: str = "qwen2.5-coder:3b"
    ollama_enabled: bool = True
    custom_llm_base_url: str = ""
    custom_llm_api_key: SecretStr = SecretStr("")
    custom_llm_model: str = ""
    llm_timeout_seconds: float = Field(default=30.0, ge=1.0, le=300.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_circuit_failure_threshold: int = Field(default=3, ge=1, le=20)
    llm_circuit_cooldown_seconds: float = Field(default=30.0, ge=1.0, le=600.0)
    prompt_version: str = "kr-rag-v2.1"

    # Temporal & verification
    verification_mode: VerificationMode = VerificationMode.NONE
    verification_policy: VerificationPolicy = VerificationPolicy.WARN
    enable_temporal_llm_classifier: bool = False

    # Web verification
    web_search_enabled: bool = True
    web_fetch_timeout_seconds: float = Field(default=10.0, ge=1.0, le=60.0)
    web_max_response_bytes: int = Field(default=2_097_152, ge=4096)
    web_max_redirects: int = Field(default=3, ge=0, le=10)
    web_max_candidates: int = Field(default=3, ge=1, le=10)
    allow_arbitrary_web_fetch: bool = True

    # Query, session, rate limits
    max_query_chars: int = Field(default=4000, ge=16, le=32000)
    session_ttl_seconds: int = Field(default=86400, ge=60)
    session_max_turns: int = Field(default=40, ge=1, le=500)
    session_max_history_chars: int = Field(default=16_000, ge=500)
    history_window_turns: int = Field(default=4, ge=0, le=20)
    history_max_tokens: int = Field(default=900, ge=100, le=8000)
    rate_limit_requests_per_minute: int = Field(default=60, ge=1, le=10_000)
    max_concurrent_queries_per_tenant: int = Field(default=4, ge=1, le=64)
    max_tokens_per_minute_per_tenant: int = Field(default=120_000, ge=1000, le=10_000_000)
    estimated_tokens_reserve_per_query: int = Field(default=2400, ge=64, le=64_000)

    enable_diagnostics: bool = True
    log_level: str = "INFO"

    @model_validator(mode="after")
    def validate_security_invariants(self) -> Settings:
        if "*" in self.allowed_origins:
            raise ValueError("Wildcard CORS origin '*' is forbidden.")
        if self.chunk_max_tokens < self.chunk_target_tokens:
            raise ValueError("chunk_max_tokens must be >= chunk_target_tokens.")
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError("chunk_overlap_tokens must be < chunk_target_tokens.")
        is_prod = self.env.strip().lower() in ("prod", "production")
        if is_prod and self.auth_mode == AuthMode.LOCAL:
            raise ValueError(
                "Production environment cannot use KR_AUTH_MODE=local. "
                "Set KR_AUTH_MODE=api_key with strong API keys."
            )
        if self.auth_mode == AuthMode.LOCAL and not is_loopback_host(self.host):
            raise ValueError(
                f"Local auth mode can only bind to loopback hosts, got '{self.host}'. "
                "Set KR_AUTH_MODE=api_key for non-local deployments."
            )
        if self.auth_mode == AuthMode.API_KEY:
            parsed = self.parsed_api_keys()
            if not parsed:
                raise ValueError(
                    "KR_AUTH_MODE=api_key requires at least one entry in KR_API_KEYS_JSON."
                )
            weak_placeholders = {"replace-with-strong-random-key", "changeme", "secret", "test"}
            for entry in parsed:
                key_val = str(entry["key"]).strip()
                if is_prod and (key_val.lower() in weak_placeholders or len(key_val) < 16):
                    raise ValueError(
                        "Production API keys must be at least 16 characters and not placeholder values."
                    )
        if self.custom_llm_base_url.strip():
            lowered_url = self.custom_llm_base_url.strip().lower()
            if not lowered_url.startswith("https://") and not self.allow_local_custom_provider:
                raise ValueError(
                    "KR_CUSTOM_LLM_BASE_URL must use HTTPS unless KR_ALLOW_LOCAL_CUSTOM_PROVIDER=true."
                )
        self.parsed_embedding_checksums()
        return self

    def parsed_embedding_checksums(self) -> dict[str, str]:
        try:
            data = json.loads(self.embedding_checksums_json or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid KR_EMBEDDING_CHECKSUMS_JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("KR_EMBEDDING_CHECKSUMS_JSON must be a JSON object.")
        out: dict[str, str] = {}
        for filename, digest in data.items():
            if not isinstance(filename, str) or not isinstance(digest, str):
                raise ValueError(
                    "KR_EMBEDDING_CHECKSUMS_JSON entries must map filename to SHA-256."
                )
            cleaned = digest.strip().lower()
            if len(cleaned) != 64 or any(ch not in "0123456789abcdef" for ch in cleaned):
                raise ValueError(
                    f"Invalid SHA-256 digest for '{filename}' in KR_EMBEDDING_CHECKSUMS_JSON."
                )
            out[filename] = cleaned
        return out

    def computed_tokens_reserve_per_query(self, query_chars: int = 0) -> int:
        """Estimate worst-case token reserve from configured evidence/history/output/verification bounds."""
        verifier_tokens = (
            self.max_evidence_tokens + self.llm_max_output_tokens
            if self.verification_mode == VerificationMode.LLM
            else 0
        )
        revision_tokens = (
            self.max_evidence_tokens + self.llm_max_output_tokens
            if self.verification_policy == VerificationPolicy.REVISE
            else 0
        )
        structural_overhead = 512
        calculated = (
            (max(0, query_chars) // 4)
            + self.max_evidence_tokens
            + self.history_max_tokens
            + self.llm_max_output_tokens
            + verifier_tokens
            + revision_tokens
            + structural_overhead
        )
        return min(
            self.max_tokens_per_minute_per_tenant,
            max(calculated, self.estimated_tokens_reserve_per_query),
        )

    def allowed_models_for(self, provider: ProviderId) -> frozenset[str]:
        allowed = set(self.model_allowlist.get(provider.value, []))
        configured = self.get_provider_model(provider)
        if configured:
            allowed.add(configured)
        endpoint = PROVIDER_ALLOWLIST.get(provider)
        if endpoint and endpoint.default_model:
            allowed.add(endpoint.default_model)
        return frozenset(m for m in allowed if m)

    def parsed_api_keys(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.api_keys_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid KR_API_KEYS_JSON: {exc}") from exc
        if not isinstance(data, list):
            raise ValueError("KR_API_KEYS_JSON must be a JSON array.")
        entries: list[dict[str, Any]] = []
        for entry in data:
            if not isinstance(entry, dict):
                raise ValueError("Each KR_API_KEYS_JSON entry must be an object.")
            for required in ("key", "principal_id", "tenant_id"):
                if not str(entry.get(required, "")).strip():
                    raise ValueError(f"KR_API_KEYS_JSON entry missing '{required}'.")
            entries.append(entry)
        return entries

    def get_provider_api_key(self, provider: ProviderId) -> str:
        mapping = {
            ProviderId.GEMINI: self.gemini_api_key,
            ProviderId.OPENROUTER: self.openrouter_api_key,
            ProviderId.NVIDIA: self.nvidia_api_key,
            ProviderId.CUSTOM: self.custom_llm_api_key,
        }
        secret = mapping.get(provider)
        return secret.get_secret_value().strip() if secret else ""

    def get_provider_model(self, provider: ProviderId) -> str:
        mapping = {
            ProviderId.GEMINI: self.gemini_model,
            ProviderId.OPENROUTER: self.openrouter_model,
            ProviderId.NVIDIA: self.nvidia_model,
            ProviderId.OLLAMA: self.ollama_model,
            ProviderId.CUSTOM: self.custom_llm_model,
        }
        return mapping.get(provider, "").strip()

    def get_provider_base_url(self, provider: ProviderId) -> str | None:
        if provider == ProviderId.CUSTOM:
            return self.custom_llm_base_url.strip() or None
        endpoint = PROVIDER_ALLOWLIST.get(provider)
        return endpoint.base_url if endpoint else None

    def retrieval_config_hash(self) -> str:
        payload = {
            "embedding_model": self.embedding_model,
            "embedding_version": self.embedding_version,
            "reranker_enabled": self.reranker_enabled,
            "reranker_model": self.reranker_model if self.reranker_enabled else None,
            "reranker_candidate_k": self.reranker_candidate_k,
            "chunk_target_tokens": self.chunk_target_tokens,
            "chunk_max_tokens": self.chunk_max_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "rrf_k": self.rrf_k,
            "candidate_pool_k": self.candidate_pool_k,
            "max_evidence_chunks": self.max_evidence_chunks,
            "max_chunks_per_source": self.max_chunks_per_source,
            "max_evidence_tokens": self.max_evidence_tokens,
            "near_dup_jaccard_threshold": self.near_dup_jaccard_threshold,
            "min_rrf_threshold": self.min_rrf_threshold,
            "min_dense_score": self.min_dense_score,
            "min_bm25_score": self.min_bm25_score,
            "prompt_version": self.prompt_version,
            "verification_mode": self.verification_mode.value,
            "verification_policy": self.verification_policy.value,
            "web_search_enabled": self.web_search_enabled,
            "web_max_candidates": self.web_max_candidates,
            "enable_temporal_llm_classifier": self.enable_temporal_llm_classifier,
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
