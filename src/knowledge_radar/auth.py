"""Authentication and principal/tenant resolution."""

from __future__ import annotations

import hashlib
import hmac

from knowledge_radar.config import Settings, is_loopback_host
from knowledge_radar.domain.enums import AuthMode
from knowledge_radar.domain.models import Principal
from knowledge_radar.errors import AuthenticationError, AuthorizationError

LOCAL_PRINCIPAL_ID = "local-user"
LOCAL_TENANT_ID = "local-tenant"


class Authenticator:
    """Resolves authenticated principals from loopback-local or API-key credentials."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._hashed_keys: list[tuple[str, Principal]] = []
        if settings.auth_mode == AuthMode.API_KEY:
            for entry in settings.parsed_api_keys():
                key_hash = hashlib.sha256(str(entry["key"]).strip().encode("utf-8")).hexdigest()
                principal = Principal(
                    principal_id=str(entry["principal_id"]).strip(),
                    tenant_id=str(entry["tenant_id"]).strip(),
                    display_name=str(entry.get("display_name") or entry["principal_id"]).strip(),
                    auth_mode=AuthMode.API_KEY,
                    is_admin=bool(entry.get("is_admin", False)),
                    max_documents=int(entry.get("max_documents", settings.max_tenant_documents)),
                    max_chunks=int(entry.get("max_chunks", settings.max_tenant_chunks)),
                )
                self._hashed_keys.append((key_hash, principal))

    def local_principal(self) -> Principal:
        return Principal(
            principal_id=LOCAL_PRINCIPAL_ID,
            tenant_id=LOCAL_TENANT_ID,
            display_name="Local User",
            auth_mode=AuthMode.LOCAL,
            is_admin=True,
            max_documents=self.settings.max_tenant_documents,
            max_chunks=self.settings.max_tenant_chunks,
        )

    def authenticate(
        self,
        *,
        api_key: str | None = None,
        client_host: str | None = None,
    ) -> Principal:
        if self.settings.auth_mode == AuthMode.LOCAL:
            if client_host is not None and not is_loopback_host(client_host):
                raise AuthenticationError(
                    "Local single-user mode only accepts loopback connections."
                )
            return self.local_principal()

        if not api_key or not api_key.strip():
            raise AuthenticationError("Missing API key.")

        candidate_hash = hashlib.sha256(api_key.strip().encode("utf-8")).hexdigest()
        matched: Principal | None = None
        for stored_hash, principal in self._hashed_keys:
            if hmac.compare_digest(candidate_hash, stored_hash):
                matched = principal
        if matched is None:
            raise AuthenticationError("Invalid API key.")
        return matched


def ensure_tenant_match(principal: Principal, resource_tenant_id: str) -> None:
    if not hmac.compare_digest(principal.tenant_id, resource_tenant_id):
        raise AuthorizationError("Access denied for this tenant resource.")
