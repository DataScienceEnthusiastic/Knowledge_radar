# Security Model

## Threat Model & Implemented Controls

| Threat | Control | Verification |
| :--- | :--- | :--- |
| Unauthenticated access / non-loopback local mode | `Settings` refuses non-loopback host in `KR_AUTH_MODE=local`; `Authenticator` requires loopback client host in local mode and constant-time SHA-256 `X-API-Key` / `Bearer` comparison in `api_key` mode. | `test_local_mode_refuses_non_loopback_and_wildcard_cors`, `test_auth_and_cross_tenant_isolation` |
| Cross-tenant data leakage / IDOR | `tenant_id` comes solely from `Principal`; `QueryRequest` uses `extra="forbid"` so client `tenant_id` is rejected (`422`). Every repository method filters by `tenant_id`; cross-tenant document/job/session access returns `404`/`403`. | `test_auth_and_cross_tenant_isolation` |
| Wildcard CORS / Host header / CSRF | Wildcard CORS rejected at config load; `CORSMiddleware` uses explicit allowlist with `allow_credentials=False`; `TrustedHostMiddleware` validates `Host`; CSRF token match required when session cookies exist; security headers (`CSP`, `nosniff`, `DENY`, `no-referrer`) set on every response. | `test_auth_and_cross_tenant_isolation` |
| Arbitrary LLM endpoint SSRF / key exfiltration | `cloud_base_url` removed from API schema. Fixed `PROVIDER_ALLOWLIST` endpoints only; admin `KR_CUSTOM_LLM_BASE_URL` must use HTTPS and pass SSRF resolution checks. Secret regex redaction runs in structured logs and error responses. | `test_auth_and_cross_tenant_isolation`, `test_prompt_injection_delimiters_and_secret_redaction` |
| Web fetch SSRF / DNS rebinding / redirects | `SafeHTTPClient` allows `http`/`https` only, rejects embedded credentials, resolves all A/AAAA records, blocks private/loopback/link-local/reserved/multicast/unspecified and IPv4-mapped IPv6 addresses, pins the validated IP with original `Host` header and TLS SNI verification, manually validates every redirect hop, and enforces response byte caps. | `test_ssrf_blocks_private_metadata_credentials_schemes_and_rebinding` |
| Prompt injection | Evidence is tenant-filtered before prompt construction, wrapped in `<evidence id="E#" trusted="false">` delimiters with closing-tag escaping, separated from system rules, and validated post-generation via strict `[E#]` checks. | `test_prompt_injection_delimiters_and_secret_redaction` |
| Frontend XSS | Legacy unsanitized HTML template removed. Streamlit UI sanitizes untrusted markdown via `sanitize_markdown`, strips scripts/styles, escapes HTML tags, validates `http`/`https` URLs only, and escapes filenames/titles. | `test_xss_sanitization_neutralizes_scripts_handlers_and_urls` |
| Upload / parser DoS | Streaming chunked upload limits (`413`), magic-byte sniffing (`415`), PDF page/char/timeout caps, Pillow `MAX_IMAGE_PIXELS` bomb checks, bounded background queue/worker pool, per-tenant doc/chunk quotas, and sliding-window rate limiter (`429`). | `test_upload_limits_magic_bytes_and_rate_limiting`, `test_pdf_two_column_order_page_limit_and_image_limitations` |

## Deployment Warnings

- Never run `KR_AUTH_MODE=local` behind a reverse proxy on a shared network; switch to `KR_AUTH_MODE=api_key`.
- BYOK (`KR_ALLOW_BYOK`) is automatically disabled when `KR_ENV != "local"` and `KR_AUTH_MODE != "local"`.
- In multi-user public deployments where outbound arbitrary webpage fetching is undesired, set `KR_ALLOW_ARBITRARY_WEB_FETCH=false`.
- Current `.venv` contained legacy leftover packages (`chromadb`, `pypdf`, `orjson`, etc.) flagged by `pip-audit`; install into a clean virtual environment from `uv.lock` and monitor upstream advisories (notably `pillow` 12.x -> 13.x and `certifi`/`filelock`/`soupsieve`).
