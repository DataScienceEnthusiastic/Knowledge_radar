"""SSRF-safe HTTP client with DNS pinning, total deadlines, port policy, decompression & size caps."""

from __future__ import annotations

import http.client
import ipaddress
import json
import socket
import ssl
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urljoin, urlparse, urlunparse

from knowledge_radar.errors import PayloadTooLargeError, SSRFError

DEFAULT_ALLOWED_PORTS: frozenset[int] = frozenset({80, 443})
MAX_HEADER_COUNT = 100
MAX_HEADER_BYTES = 65_536
MAX_DECOMPRESSION_RATIO = 10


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


def _format_host_header(hostname: str, scheme: str, port: int) -> str:
    display_host = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    if (scheme == "https" and port != 443) or (scheme == "http" and port != 80):
        return f"{display_host}:{port}"
    return display_host


def _encode_idna_hostname(hostname: str) -> str:
    cleaned = hostname.strip().strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return cleaned
    except ValueError:
        pass
    try:
        return cleaned.encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise SSRFError(f"Invalid internationalized hostname '{hostname}': {exc}") from exc


def validate_url_and_resolve(
    url: str,
    *,
    resolver: Any = socket.getaddrinfo,
    block_private: bool = True,
    require_https: bool = False,
    allowed_ports: frozenset[int] | None = DEFAULT_ALLOWED_PORTS,
) -> tuple[str, str, int, list[str]]:
    """Validate URL scheme/host/credentials/port and resolve all A/AAAA records.

    Returns (normalized_url_without_fragment, ascii_hostname, port, validated_ip_list).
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

    raw_hostname = parsed.hostname
    if not raw_hostname:
        raise SSRFError("URL is missing a hostname.")

    hostname = _encode_idna_hostname(raw_hostname)
    try:
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise SSRFError("URL contains an invalid port.") from exc
    if port <= 0 or port > 65535:
        raise SSRFError("URL contains an invalid port.")
    if allowed_ports is not None and port not in allowed_ports:
        raise SSRFError(f"Disallowed port {port}; only {sorted(allowed_ports)} permitted.")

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

    normalized_netloc = _format_host_header(hostname, scheme, port)
    normalized_url = urlunparse(
        (scheme, normalized_netloc, parsed.path or "/", parsed.params, parsed.query, "")
    )
    return normalized_url, hostname, port, ips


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
        )
        self.sock = self._ssl_context.wrap_socket(raw_sock, server_hostname=self._server_hostname)


def _decompress_bounded(raw: bytes, encoding: str, max_bytes: int) -> bytes:
    enc = encoding.strip().lower()
    if not enc or enc == "identity":
        return raw
    if enc not in ("gzip", "deflate"):
        raise SSRFError(f"Unsupported response Content-Encoding '{enc}'.")
    wbits = 16 + zlib.MAX_WBITS if enc == "gzip" else zlib.MAX_WBITS
    decompressor = zlib.decompressobj(wbits)
    try:
        output = decompressor.decompress(raw, max_bytes + 1)
        if len(output) > max_bytes or decompressor.unconsumed_tail:
            raise PayloadTooLargeError(f"Decompressed response exceeded limit ({max_bytes} bytes).")
        tail = decompressor.flush()
    except zlib.error as exc:
        raise SSRFError(f"Invalid compressed HTTP response: {exc}") from exc
    total = output + tail
    if len(total) > max_bytes:
        raise PayloadTooLargeError(f"Decompressed response exceeded limit ({max_bytes} bytes).")
    if raw and len(total) > len(raw) * MAX_DECOMPRESSION_RATIO and len(total) > 65_536:
        raise PayloadTooLargeError("Response exceeded maximum allowed decompression ratio.")
    return total


class SafeHTTPClient:
    """HTTP client enforcing SSRF checks, IP pinning, total deadlines, port policy, and size caps."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 10.0,
        max_response_bytes: int = 2_097_152,
        max_redirects: int = 3,
        user_agent: str = "KnowledgeRadar/2.0-rc1 (+https://github.com/DataScienceEnthusiastic/Knowledge_radar)",
        block_private: bool = True,
        allow_arbitrary_fetch: bool = True,
        allowed_ports: frozenset[int] | None = DEFAULT_ALLOWED_PORTS,
        resolver: Any = socket.getaddrinfo,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self.max_redirects = max_redirects
        self.user_agent = user_agent
        self.block_private = block_private
        self.allow_arbitrary_fetch = allow_arbitrary_fetch
        self.allowed_ports = allowed_ports
        self._resolver = resolver
        self._ssl_context = ssl_context or ssl.create_default_context()

    def _remaining(self, deadline: float, hostname: str) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise SSRFError(f"HTTP request to '{hostname}' exceeded total deadline.")
        return remaining

    def _execute(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        follow_redirects: bool = True,
        require_https: bool = False,
        block_private_override: bool | None = None,
        allowed_ports_override: frozenset[int] | None = None,
        enforce_allow_arbitrary: bool = True,
    ) -> SafeHTTPResponse:
        if enforce_allow_arbitrary and not self.allow_arbitrary_fetch:
            raise SSRFError("Arbitrary external URL fetching is disabled by server configuration.")

        deadline = time.monotonic() + self.timeout_seconds
        current_url = url
        prev_scheme: str | None = None
        block_priv = (
            self.block_private if block_private_override is None else block_private_override
        )
        ports = self.allowed_ports if allowed_ports_override is None else allowed_ports_override

        request_headers = {"User-Agent": self.user_agent, "Accept-Encoding": "identity"}
        if headers:
            for key, value in headers.items():
                if key.lower() not in ("host", "content-length"):
                    request_headers[key] = value
        if body is not None:
            request_headers["Content-Length"] = str(len(body))

        max_hops = self.max_redirects if follow_redirects else 0
        for hop in range(max_hops + 1):
            remaining = self._remaining(deadline, current_url)
            normalized_url, hostname, port, ips = validate_url_and_resolve(
                current_url,
                resolver=self._resolver,
                block_private=block_priv,
                require_https=require_https,
                allowed_ports=ports,
            )
            parsed = urlparse(normalized_url)
            if prev_scheme == "https" and parsed.scheme == "http":
                raise SSRFError("Refusing HTTPS-to-HTTP redirect downgrade.")
            prev_scheme = parsed.scheme

            target_path = parsed.path or "/"
            if parsed.query:
                target_path = f"{target_path}?{parsed.query}"
            host_header = _format_host_header(hostname, parsed.scheme, port)
            pinned_ip = ips[0]

            conn: http.client.HTTPConnection
            if parsed.scheme == "https":
                conn = _PinnedHTTPSConnection(
                    pinned_ip=pinned_ip,
                    server_hostname=hostname,
                    port=port,
                    timeout=remaining,
                    context=self._ssl_context,
                )
            else:
                conn = _PinnedHTTPConnection(
                    pinned_ip=pinned_ip,
                    port=port,
                    timeout=remaining,
                )

            try:
                conn.request(
                    method,
                    target_path,
                    body=body,
                    headers={**request_headers, "Host": host_header, "Connection": "close"},
                )
                if conn.sock is not None:
                    conn.sock.settimeout(self._remaining(deadline, hostname))
                resp = conn.getresponse()

                raw_headers = resp.getheaders()
                if len(raw_headers) > MAX_HEADER_COUNT:
                    raise SSRFError("Remote response exceeded maximum allowed header count.")
                header_bytes = sum(len(k) + len(v) for k, v in raw_headers)
                if header_bytes > MAX_HEADER_BYTES:
                    raise SSRFError("Remote response exceeded maximum allowed header size.")
                resp_headers = {k.lower(): v for k, v in raw_headers}

                if follow_redirects and resp.status in (301, 302, 303, 307, 308):
                    location = resp_headers.get("location")
                    if not location:
                        raise SSRFError("Redirect response missing Location header.")
                    if hop >= max_hops:
                        raise SSRFError(f"Exceeded maximum redirects ({max_hops}).")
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
                    if conn.sock is not None:
                        conn.sock.settimeout(self._remaining(deadline, hostname))
                    else:
                        self._remaining(deadline, hostname)
                    part = resp.read(65536)
                    if not part:
                        break
                    total += len(part)
                    if total > self.max_response_bytes:
                        raise PayloadTooLargeError(
                            f"Remote response exceeded limit ({self.max_response_bytes} bytes)."
                        )
                    chunks.append(part)

                raw_body = b"".join(chunks)
                decoded_body = _decompress_bounded(
                    raw_body,
                    resp_headers.get("content-encoding", ""),
                    self.max_response_bytes,
                )
                return SafeHTTPResponse(
                    url=normalized_url,
                    status_code=resp.status,
                    headers=resp_headers,
                    body=decoded_body,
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

        raise SSRFError(f"Exceeded maximum redirects ({max_hops}).")

    def get(self, url: str, *, headers: dict[str, str] | None = None) -> SafeHTTPResponse:
        return self._execute("GET", url, headers=headers, follow_redirects=True)

    def post_json(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        require_https: bool = True,
        block_private: bool = True,
        allowed_ports: frozenset[int] | None = None,
    ) -> SafeHTTPResponse:
        """Send a pinned, non-redirecting JSON POST for admin-configured custom LLM endpoints."""
        encoded = json.dumps(payload).encode("utf-8")
        req_headers = {"Content-Type": "application/json", **(headers or {})}
        return self._execute(
            "POST",
            url,
            headers=req_headers,
            body=encoded,
            follow_redirects=False,
            require_https=require_https,
            block_private_override=block_private,
            allowed_ports_override=allowed_ports,
            enforce_allow_arbitrary=False,
        )
