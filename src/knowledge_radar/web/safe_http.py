"""SSRF-safe HTTP client with DNS validation, IP pinning, TLS SNI verification, and size limits."""

from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urljoin, urlparse

from knowledge_radar.errors import PayloadTooLargeError, SSRFError


@dataclass(frozen=True)
class SafeHTTPResponse:
    url: str
    status_code: int
    headers: dict[str, str]
    body: bytes
    content_type: str = ""
    etag: str | None = None
    last_modified: str | None = None
    resolved_ips: tuple[str, ...] = field(default_factory=tuple)


class HTTPFetcher(Protocol):
    def get(self, url: str, *, headers: dict[str, str] | None = None) -> SafeHTTPResponse: ...


def _is_blocked_ip(raw_ip: str) -> bool:
    ip = ipaddress.ip_address(raw_ip.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def validate_url_and_resolve(
    url: str,
    *,
    resolver: Any = socket.getaddrinfo,
    block_private: bool = True,
    require_https: bool = False,
) -> tuple[str, str, int, list[str]]:
    """Validate URL scheme/host/credentials and resolve all A/AAAA records.

    Returns (normalized_url, hostname, port, validated_ip_list).
    """
    cleaned = url.strip()
    if not cleaned:
        raise SSRFError("URL cannot be empty.")

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    allowed_schemes = ("https",) if require_https else ("http", "https")
    if scheme not in allowed_schemes:
        raise SSRFError(f"Disallowed URL scheme '{scheme}'.")
    if parsed.username is not None or parsed.password is not None:
        raise SSRFError("URLs containing embedded credentials are forbidden.")

    hostname = parsed.hostname
    if not hostname:
        raise SSRFError("URL is missing a hostname.")

    port = parsed.port or (443 if scheme == "https" else 80)
    if port <= 0 or port > 65535:
        raise SSRFError("URL contains an invalid port.")

    try:
        addr_info = resolver(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise SSRFError(f"Failed to resolve host '{hostname}': {exc}") from exc

    ips: list[str] = []
    seen: set[str] = set()
    for info in addr_info:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0])
        if ip_str in seen:
            continue
        seen.add(ip_str)
        if block_private and _is_blocked_ip(ip_str):
            raise SSRFError(f"Host '{hostname}' resolves to blocked address '{ip_str}'.")
        ips.append(ip_str)

    if not ips:
        raise SSRFError(f"No IP addresses resolved for host '{hostname}'.")

    return parsed.geturl(), hostname, port, ips


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, pinned_ip: str, port: int, timeout: float) -> None:
        super().__init__(host=pinned_ip, port=port, timeout=timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Connects to a pre-validated IP while verifying TLS cert and SNI against original host."""

    def __init__(
        self,
        pinned_ip: str,
        server_hostname: str,
        port: int,
        timeout: float,
        context: ssl.SSLContext,
    ) -> None:
        super().__init__(host=server_hostname, port=port, timeout=timeout, context=context)
        self._pinned_ip = pinned_ip
        self._server_hostname = server_hostname
        self._ssl_context = context

    def connect(self) -> None:
        raw_sock = socket.create_connection(
            (self._pinned_ip, self.port),
            timeout=self.timeout,
            source_address=self.source_address,
        )
        if self._tunnel_host:
            self.sock = raw_sock
            self._tunnel()
        self.sock = self._ssl_context.wrap_socket(raw_sock, server_hostname=self._server_hostname)


class SafeHTTPClient:
    """HTTP client enforcing SSRF checks, IP pinning, manual redirect validation, and size caps."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 10.0,
        max_response_bytes: int = 2_097_152,
        max_redirects: int = 3,
        user_agent: str = "KnowledgeRadar/2.0 (+https://github.com/DataScienceEnthusiastic/Knowledge_radar)",
        block_private: bool = True,
        allow_arbitrary_fetch: bool = True,
        resolver: Any = socket.getaddrinfo,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self.max_redirects = max_redirects
        self.user_agent = user_agent
        self.block_private = block_private
        self.allow_arbitrary_fetch = allow_arbitrary_fetch
        self._resolver = resolver
        self._ssl_context = ssl_context or ssl.create_default_context()

    def get(self, url: str, *, headers: dict[str, str] | None = None) -> SafeHTTPResponse:
        if not self.allow_arbitrary_fetch:
            raise SSRFError("Arbitrary external URL fetching is disabled by server configuration.")

        current_url = url
        request_headers = {"User-Agent": self.user_agent, "Accept-Encoding": "identity"}
        if headers:
            for key, value in headers.items():
                if key.lower() not in ("host", "content-length"):
                    request_headers[key] = value

        for hop in range(self.max_redirects + 1):
            normalized_url, hostname, port, ips = validate_url_and_resolve(
                current_url,
                resolver=self._resolver,
                block_private=self.block_private,
            )
            parsed = urlparse(normalized_url)
            target_path = parsed.path or "/"
            if parsed.query:
                target_path = f"{target_path}?{parsed.query}"

            host_header = hostname
            if (parsed.scheme == "https" and port != 443) or (
                parsed.scheme == "http" and port != 80
            ):
                host_header = f"{hostname}:{port}"

            pinned_ip = ips[0]
            conn: http.client.HTTPConnection
            if parsed.scheme == "https":
                conn = _PinnedHTTPSConnection(
                    pinned_ip=pinned_ip,
                    server_hostname=hostname,
                    port=port,
                    timeout=self.timeout_seconds,
                    context=self._ssl_context,
                )
            else:
                conn = _PinnedHTTPConnection(
                    pinned_ip=pinned_ip,
                    port=port,
                    timeout=self.timeout_seconds,
                )

            try:
                conn.request(
                    "GET",
                    target_path,
                    headers={**request_headers, "Host": host_header, "Connection": "close"},
                )
                resp = conn.getresponse()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}

                if resp.status in (301, 302, 303, 307, 308):
                    location = resp_headers.get("location")
                    if not location:
                        raise SSRFError("Redirect response missing Location header.")
                    if hop >= self.max_redirects:
                        raise SSRFError(f"Exceeded maximum redirects ({self.max_redirects}).")
                    current_url = urljoin(normalized_url, location)
                    continue

                content_len_raw = resp_headers.get("content-length")
                if (
                    content_len_raw
                    and content_len_raw.isdigit()
                    and (int(content_len_raw) > self.max_response_bytes)
                ):
                    raise PayloadTooLargeError(
                        f"Remote response exceeds limit ({self.max_response_bytes} bytes)."
                    )

                chunks: list[bytes] = []
                total = 0
                while True:
                    part = resp.read(65536)
                    if not part:
                        break
                    total += len(part)
                    if total > self.max_response_bytes:
                        raise PayloadTooLargeError(
                            f"Remote response exceeded limit ({self.max_response_bytes} bytes)."
                        )
                    chunks.append(part)

                body = b"".join(chunks)
                return SafeHTTPResponse(
                    url=normalized_url,
                    status_code=resp.status,
                    headers=resp_headers,
                    body=body,
                    content_type=resp_headers.get("content-type", ""),
                    etag=resp_headers.get("etag"),
                    last_modified=resp_headers.get("last-modified"),
                    resolved_ips=tuple(ips),
                )
            except (SSRFError, PayloadTooLargeError):
                raise
            except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
                raise SSRFError(f"Safe HTTP fetch failed for '{hostname}': {exc}") from exc
            finally:
                conn.close()

        raise SSRFError(f"Exceeded maximum redirects ({self.max_redirects}).")
