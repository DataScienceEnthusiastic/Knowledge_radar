# Security Model

## Threat Model & Implemented Controls

| Threat | Control | Verification |
| :--- | :--- | :--- |
| Unauthenticated / production-local exposure | `Settings` rejects `KR_AUTH_MODE=local` on non-loopback hosts and in `KR_ENV=production`; production API keys must be `>= 16` chars and non-placeholder. Streamlit refuses non-loopback `server.address` in local mode. | `test_local_mode_refuses_non_loopback_and_wildcard_cors`, `test_byok_defaults_prod_guards_and_custom_endpoint_pinning` |
| Cross-tenant leakage / IDOR | `tenant_id` comes solely from `Principal`; `QueryRequest` uses `extra="forbid"`. Every repository query, version listing, job cancellation, session lookup, and BM25/vector cache key filters by `tenant_id`. | `test_auth_and_cross_tenant_isolation` |
| BYOK / model-override abuse | `KR_ALLOW_BYOK=false` and `KR_ALLOW_ARBITRARY_MODELS=false` by default regardless of `KR_ENV`. `QueryService` and `resolve_provider_endpoint` reject disallowed keys/models (`403`) upfront before retrieval or provider calls. Per-tenant concurrency (`4`) and rolling-minute token limits (`120,000`) are enforced. | `test_auth_and_cross_tenant_isolation`, `test_byok_defaults_prod_guards_and_custom_endpoint_pinning` |
| Local-mode drive-by / CSRF / Host | Cookie-only CSRF stub removed. State-changing local requests enforce `Origin`/`Referer` allowlist and require custom header `X-KR-Local-Request: 1` (or `X-KR-Local-Secret` matching `KR_CSRF_SECRET` when configured). `TrustedHostMiddleware` validates `Host`; wildcard CORS is forbidden. | `test_local_mode_drive_by_csrf_and_origin_protection`, `test_auth_and_cross_tenant_isolation` |
| Custom LLM endpoint DNS rebinding | `cloud_base_url` removed from API schema. Admin `KR_CUSTOM_LLM_BASE_URL` uses `SafeHTTPClient.post_json` (single DNS resolution, pinned IP, TLS SNI verification, HTTPS required unless `KR_ALLOW_LOCAL_CUSTOM_PROVIDER=true`, no redirects). | `test_byok_defaults_prod_guards_and_custom_endpoint_pinning` |
| Web fetch SSRF, ports, slow-drip, bombs | `SafeHTTPClient` restricts schemes (`http`/`https`), ports (`80`/`443` by default), credentials, private/loopback/link-local/reserved/multicast/IPv4-mapped IPv6 IPs, HTTPS->HTTP downgrades, header count/bytes, response/decompressed bytes & ratio, and enforces a total deadline across DNS, connect, TLS, redirects, and body reads. | `test_ssrf_blocks_private_metadata_credentials_schemes_and_rebinding`, `test_byok_defaults_prod_guards_and_custom_endpoint_pinning` |
| Prompt injection & poisoned history | All XML attribute values (`source`, `filename`, `section`, `url`, etc.) are quote-escaped; boundary tags in text/question/claims are neutralized; prior conversation turns live inside `<untrusted_conversation_history trusted="false">` rather than authoritative `assistant` messages. Invalid `[E#]` citations are stripped and flagged. | `test_prompt_escapes_attributes_and_sandboxes_history`, `test_prompt_injection_delimiters_and_secret_redaction` |
| UI XSS / principal switching | Streamlit clears session, jobs, and BYOK input on principal change; `sanitize_markdown` strips scripts/styles, escapes raw HTML, blocks unsafe link **and image** schemes (`javascript:`, `data:`), and escapes untrusted labels. | `test_xss_sanitization_neutralizes_scripts_handlers_and_urls`, `test_streamlit_principal_switch_and_upload_bounds` |
| Upload / parser DoS | Streaming bounded upload reads (`413`), magic-byte checks (`415`), PDF page/char/timeout/OCR-timeout caps, local image pixel checks (no global `Image.MAX_IMAGE_PIXELS` mutation), multi-frame image warnings, YouTube host/segment/char/timeout caps, bounded worker pool with per-tenant concurrency limit, and sliding-window rate limiter (`429`). | `test_upload_limits_magic_bytes_and_rate_limiting`, `test_pdf_bbox_links_image_multiframe_youtube_host_and_utf8` |
| Canonical URL spoofing | Cross-domain and shared-host-subdomain `<link rel="canonical">` tags are ignored for identity and authority (`CROSS_DOMAIN_CANONICAL_IGNORED`); authority is evaluated strictly on the validated fetched host. | `test_canonical_url_spoofing_ignored_and_same_site_accepted` |

## Search & External Traffic Privacy Boundary

- `DuckDuckGoSearchProvider` and `youtube-transcript-api` operate **outside** `SafeHTTPClient`'s IP-pinning boundary because they rely on third-party SDK transports.
- Before calling DuckDuckGo, `sanitize_search_query` strips detected secrets, emails, local filesystem paths, internal IDs (`doc_*`, `chk_*`, etc.), long quoted excerpts, and truncates queries to 180 characters. Private document contents are never sent to the temporal classifier or search provider.

## Dependency Audit

- `pillow` was upgraded to `>=13.0.0,<14.0.0` in `pyproject.toml` and `uv.lock`, clearing all Pillow 12.3.0 advisories.
- Clean `uv sync --frozen --extra ui --extra dev` removes legacy packages; `pip-audit` runs cleanly with zero known vulnerabilities. Docker installs strictly from `uv.lock` (`uv sync --frozen --no-dev --extra ui`).
