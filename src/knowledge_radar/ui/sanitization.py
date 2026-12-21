"""Safe escaping and URL validation for rendering untrusted model and document content."""

from __future__ import annotations

import html
import re
from urllib.parse import urlparse

_SCRIPT_OR_STYLE_RE = re.compile(
    r"<\s*(script|style|iframe|object|embed|svg|math)[^>]*>.*?</\s*\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MARKDOWN_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)")


def sanitize_url(raw_url: str | None) -> str | None:
    """Allow only http/https URLs; return None for javascript:, data:, or malformed links."""
    if not raw_url:
        return None
    cleaned = raw_url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return None
    return cleaned


def escape_label(value: str | None) -> str:
    """Escape untrusted filenames, titles, and provider labels for safe display."""
    if not value:
        return ""
    return html.escape(value, quote=True)


def sanitize_markdown(text: str) -> str:
    """Neutralize raw HTML, scripts, event handlers, image embeds, and unsafe link schemes."""
    if not text:
        return ""
    cleaned = _SCRIPT_OR_STYLE_RE.sub("", text)
    cleaned = _HTML_TAG_RE.sub(lambda m: html.escape(m.group(0), quote=True), cleaned)

    def _check_image(match: re.Match[str]) -> str:
        alt = escape_label(match.group(1))
        target = match.group(2).strip()
        if sanitize_url(target) is None:
            return f"[blocked unsafe image: {alt}]"
        return f"[image: {alt}]({target})"

    def _check_link(match: re.Match[str]) -> str:
        label = match.group(1)
        target = match.group(2).strip()
        if sanitize_url(target) is None:
            return f"{label} (blocked unsafe link)"
        return f"[{label}]({target})"

    cleaned = _MARKDOWN_IMAGE_RE.sub(_check_image, cleaned)
    return _MARKDOWN_LINK_RE.sub(_check_link, cleaned)
