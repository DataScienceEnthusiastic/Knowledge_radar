"""Webpage extraction via SSRF-safe HTTP with canonical trust checks, DOM dedup, and dates."""

from __future__ import annotations

import codecs
import json
import re
import uuid
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup, Tag

from knowledge_radar.domain.enums import ExtractionStatus, SourceType
from knowledge_radar.domain.models import ExtractedBlock, ExtractedDocument, ExtractionWarning
from knowledge_radar.errors import ExtractionFailureError, PayloadTooLargeError
from knowledge_radar.ingestion.utils import normalize_text, sha256_bytes
from knowledge_radar.web.safe_http import HTTPFetcher

PARSER_NAME = "bs4_html"
PARSER_VERSION = "3.1.0"

_MULTI_PART_PUBLIC_SUFFIXES = frozenset(
    {
        "co.uk",
        "org.uk",
        "gov.uk",
        "ac.uk",
        "com.au",
        "org.au",
        "gov.au",
        "edu.au",
        "co.jp",
        "co.in",
        "gov.in",
        "ac.in",
        "com.br",
        "co.nz",
        "github.io",
        "gitlab.io",
        "netlify.app",
        "vercel.app",
        "pages.dev",
        "appspot.com",
        "blogspot.com",
        "wordpress.com",
        "medium.com",
        "substack.com",
        "s3.amazonaws.com",
        "cloudfront.net",
        "azurewebsites.net",
    }
)


def canonicalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path or "/"
    # Drop fragments; preserve path and query for distinct articles.
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def _registrable_site(hostname: str) -> str:
    host = hostname.strip().lower().rstrip(".")
    if not host:
        return ""
    labels = host.split(".")
    if len(labels) <= 2:
        return host
    tail_two = ".".join(labels[-2:])
    if tail_two in _MULTI_PART_PUBLIC_SUFFIXES:
        # Shared-hosting suffixes (e.g., github.io) must keep tenant subdomain distinct.
        return ".".join(labels[-3:])
    return tail_two


def _is_same_trusted_site(final_url: str, candidate_url: str) -> bool:
    final_host = (urlparse(final_url).hostname or "").lower().rstrip(".")
    cand_parsed = urlparse(candidate_url)
    if cand_parsed.scheme.lower() not in ("http", "https"):
        return False
    cand_host = (cand_parsed.hostname or "").lower().rstrip(".")
    if not final_host or not cand_host:
        return False
    if final_host == cand_host:
        return True
    return _registrable_site(final_host) == _registrable_site(cand_host)


def _extract_dates(soup: BeautifulSoup) -> tuple[str | None, str | None]:
    """Extract (published_at, modified_at) strictly without presenting modified as published."""
    published_at: str | None = None
    modified_at: str | None = None

    published_selectors: tuple[tuple[str, dict[str, Any]], ...] = (
        ("meta", {"property": "article:published_time"}),
        ("meta", {"name": "publication_date"}),
        ("meta", {"name": "publishdate"}),
        ("meta", {"name": "date"}),
        ("meta", {"itemprop": "datePublished"}),
    )
    for tag_name, attrs in published_selectors:
        el = soup.find(tag_name, attrs=attrs)
        if isinstance(el, Tag) and el.get("content"):
            value = str(el["content"]).strip()
            if value:
                published_at = value
                break

    modified_selectors: tuple[tuple[str, dict[str, Any]], ...] = (
        ("meta", {"property": "article:modified_time"}),
        ("meta", {"property": "og:updated_time"}),
        ("meta", {"itemprop": "dateModified"}),
    )
    for tag_name, attrs in modified_selectors:
        el = soup.find(tag_name, attrs=attrs)
        if isinstance(el, Tag) and el.get("content"):
            value = str(el["content"]).strip()
            if value:
                modified_at = value
                break

    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict):
                continue
            if published_at is None:
                val = item.get("datePublished")
                if isinstance(val, str) and val.strip():
                    published_at = val.strip()
            if modified_at is None:
                val = item.get("dateModified")
                if isinstance(val, str) and val.strip():
                    modified_at = val.strip()

    if published_at is None:
        time_el = soup.find("time", attrs={"datetime": True})
        if isinstance(time_el, Tag) and time_el.get("datetime"):
            published_at = str(time_el["datetime"]).strip() or None
    return published_at, modified_at


def _safe_extract_links(el: Tag, base_url: str) -> list[str]:
    links: list[str] = []
    seen: set[str] = set()
    for anchor in el.find_all("a", href=True):
        href = str(anchor.get("href", "")).strip()
        if not href:
            continue
        resolved = urljoin(base_url, href)
        parsed = urlparse(resolved)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            continue
        if resolved not in seen:
            seen.add(resolved)
            links.append(resolved)
            if len(links) >= 20:
                break
    return links


def _extract_html_content(
    html: str,
    *,
    canonical_url: str,
    content_hash: str,
    max_extracted_chars: int,
    fetched_url: str | None = None,
    etag: str | None = None,
    last_modified: str | None = None,
    fetched_at: str | None = None,
    extra_warnings: list[ExtractionWarning] | None = None,
) -> ExtractedDocument:
    soup = BeautifulSoup(html, "html.parser")
    warnings: list[ExtractionWarning] = list(extra_warnings or [])
    final_url = canonicalize_url(canonical_url)
    primary_fetched_url = canonicalize_url(fetched_url) if fetched_url else final_url
    effective_canonical = final_url

    title_tag = soup.find("title") or soup.find("meta", attrs={"property": "og:title"})
    title: str | None = None
    if isinstance(title_tag, Tag):
        title = (
            str(title_tag.get("content", "")).strip()
            if title_tag.name == "meta"
            else title_tag.get_text().strip()
        ) or None

    published_at, modified_at = _extract_dates(soup)

    claimed_canonical_url: str | None = None
    canonical_tag = soup.find("link", attrs={"rel": "canonical"})
    if isinstance(canonical_tag, Tag) and canonical_tag.get("href"):
        href = str(canonical_tag["href"]).strip()
        if href:
            resolved_canon = urljoin(final_url, href)
            if urlparse(resolved_canon).scheme.lower() in ("http", "https"):
                claimed_canonical_url = canonicalize_url(resolved_canon)
                if _is_same_trusted_site(final_url, claimed_canonical_url):
                    effective_canonical = claimed_canonical_url
                else:
                    warnings.append(
                        ExtractionWarning(
                            code="CROSS_DOMAIN_CANONICAL_IGNORED",
                            message=(
                                "Ignored cross-domain rel=canonical claim; retained fetched final URL "
                                "for document identity and authority."
                            ),
                        )
                    )

    og_url_tag = soup.find("meta", attrs={"property": "og:url"})
    claimed_og_url = (
        str(og_url_tag.get("content", "")).strip() or None if isinstance(og_url_tag, Tag) else None
    )

    for noise in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        noise.decompose()

    container = soup.find("article") or soup.find("main") or soup.body or soup
    blocks: list[ExtractedBlock] = []
    section_stack: list[str] = []
    seen_texts: set[str] = set()
    consumed_nodes: set[int] = set()
    char_cursor = 0
    order = 1
    table_count = 0

    def _check_char_limit(next_cursor: int) -> None:
        if next_cursor > max_extracted_chars:
            raise PayloadTooLargeError(
                f"Extracted webpage text exceeded {max_extracted_chars} characters."
            )

    for el in container.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "table"]):
        if not isinstance(el, Tag):
            continue
        if any(id(parent) in consumed_nodes for parent in el.parents):
            continue
        tag = el.name.lower()

        if tag == "table":
            consumed_nodes.add(id(el))
            headers: list[str] = []
            rows: list[list[str]] = []
            for tr in el.find_all("tr"):
                ths = tr.find_all("th")
                if ths and not headers:
                    headers = [normalize_text(th.get_text(" ")) for th in ths]
                else:
                    cells = tr.find_all(["td", "th"])
                    if cells:
                        rows.append([normalize_text(c.get_text(" ")) for c in cells])
            if not headers and rows:
                headers = [f"Col_{i + 1}" for i in range(len(rows[0]))]
            if not headers and not rows:
                continue
            table_count += 1
            table_text = "\n".join([", ".join(headers), *[" | ".join(r) for r in rows]])
            _check_char_limit(char_cursor + len(table_text) + 1)
            blocks.append(
                ExtractedBlock(
                    element_type="table",
                    text=table_text,
                    page_number=1,
                    section_path=list(section_stack),
                    reading_order=order,
                    table_id=f"web_t{table_count}",
                    table_headers=headers,
                    table_rows=rows,
                    char_start=char_cursor,
                    char_end=char_cursor + len(table_text),
                    extraction_method="html_table",
                    link_targets=_safe_extract_links(el, final_url),
                )
            )
            char_cursor += len(table_text) + 1
            order += 1
            continue

        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            txt = normalize_text(el.get_text(" "))
            if not txt:
                continue
            _check_char_limit(char_cursor + len(txt) + 1)
            level = int(tag[1])
            if level == 1:
                section_stack = [txt]
            elif len(section_stack) >= level:
                section_stack = [*section_stack[: level - 1], txt]
            else:
                section_stack.append(txt)
            blocks.append(
                ExtractedBlock(
                    element_type="heading",
                    text=txt,
                    page_number=1,
                    section_path=list(section_stack),
                    reading_order=order,
                    char_start=char_cursor,
                    char_end=char_cursor + len(txt),
                    extraction_method="html_dom",
                    link_targets=_safe_extract_links(el, final_url),
                )
            )
            char_cursor += len(txt) + 1
            order += 1
            continue

        if tag == "li":
            consumed_nodes.add(id(el))
        txt = normalize_text(el.get_text(" " if tag != "pre" else ""))
        if not txt or len(txt) < 3:
            continue
        fingerprint = re.sub(r"\s+", " ", txt.lower())
        if fingerprint in seen_texts:
            continue
        seen_texts.add(fingerprint)
        _check_char_limit(char_cursor + len(txt) + 1)
        elem_type = "code" if tag == "pre" else ("list" if tag == "li" else "paragraph")
        blocks.append(
            ExtractedBlock(
                element_type=elem_type,
                text=txt,
                page_number=1,
                section_path=list(section_stack),
                reading_order=order,
                char_start=char_cursor,
                char_end=char_cursor + len(txt),
                extraction_method="html_dom",
                link_targets=_safe_extract_links(el, final_url),
            )
        )
        char_cursor += len(txt) + 1
        order += 1

    if not blocks:
        warnings.append(
            ExtractionWarning(
                code="NO_MAIN_CONTENT",
                message=(
                    "No extractable static HTML content found. "
                    "JavaScript-rendered pages are not executed."
                ),
            )
        )

    status = (
        ExtractionStatus.PARTIAL
        if not blocks
        else (ExtractionStatus.SUCCEEDED_WITH_WARNINGS if warnings else ExtractionStatus.SUCCEEDED)
    )
    return ExtractedDocument(
        source_type=SourceType.WEBPAGE,
        logical_source_key=f"web:{effective_canonical}",
        canonical_url=effective_canonical,
        title=title or effective_canonical,
        content_hash=content_hash,
        raw_char_count=char_cursor,
        page_count=1,
        parser_name=PARSER_NAME,
        parser_version=PARSER_VERSION,
        status=status,
        blocks=blocks,
        warnings=warnings,
        metadata={
            "table_count": table_count,
            "fetched_url": primary_fetched_url,
            "final_url": final_url,
            "claimed_canonical_url": claimed_canonical_url,
            "claimed_og_url": claimed_og_url,
            "canonical_url": effective_canonical,
            "modified_at": modified_at,
        },
        etag=etag,
        last_modified=last_modified,
        published_at=published_at,
        modified_at=modified_at,
        fetched_at=fetched_at or datetime.now(UTC).isoformat(),
    )


def _decode_response_bytes(body: bytes, content_type: str) -> tuple[str, list[ExtractionWarning]]:
    warnings: list[ExtractionWarning] = []
    charset = "utf-8"
    if "charset=" in content_type:
        candidate = content_type.split("charset=", 1)[1].split(";", 1)[0].strip().strip("\"'")
        if candidate:
            try:
                codecs.lookup(candidate)
                charset = candidate
            except LookupError:
                warnings.append(
                    ExtractionWarning(
                        code="INVALID_CHARSET",
                        message=f"Unknown Content-Type charset '{candidate[:40]}'; decoded as UTF-8.",
                    )
                )
    try:
        return body.decode(charset, errors="strict"), warnings
    except UnicodeDecodeError:
        warnings.append(
            ExtractionWarning(
                code="LOSSY_DECODING",
                message=f"Response body contained invalid {charset} byte sequences; replacement characters were inserted.",
            )
        )
        return body.decode(charset, errors="replace"), warnings


def extract_webpage(
    url: str,
    http_client: HTTPFetcher,
    *,
    max_extracted_chars: int = 2_000_000,
) -> ExtractedDocument:
    """Fetch and extract a static HTML page via the SSRF-safe HTTP client."""
    resp = http_client.get(url)
    if resp.status_code >= 400:
        raise ExtractionFailureError(f"Webpage returned HTTP {resp.status_code}.")

    content_type = resp.content_type.lower()
    if content_type and not any(
        ct in content_type for ct in ("text/html", "application/xhtml", "text/plain")
    ):
        raise ExtractionFailureError(f"Unsupported webpage Content-Type '{content_type}'.")

    html, decode_warnings = _decode_response_bytes(resp.body, content_type)
    return _extract_html_content(
        html,
        canonical_url=resp.url,
        fetched_url=url,
        content_hash=sha256_bytes(resp.body),
        max_extracted_chars=max_extracted_chars,
        etag=resp.etag or resp.headers.get("etag"),
        last_modified=resp.last_modified or resp.headers.get("last-modified"),
        fetched_at=datetime.now(UTC).isoformat(),
        extra_warnings=decode_warnings,
    )


def extract_text_document(
    file_bytes: bytes,
    *,
    filename: str = "document.txt",
    max_extracted_chars: int = 2_000_000,
    strict_utf8: bool = True,
) -> ExtractedDocument:
    """Extract structured heading/paragraph blocks from UTF-8 plain text or Markdown."""
    warnings: list[ExtractionWarning] = []
    if strict_utf8:
        try:
            raw = file_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ExtractionFailureError(
                f"Text document '{filename}' is not valid UTF-8: {exc}"
            ) from exc
    else:
        try:
            raw = file_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            raw = file_bytes.decode("utf-8", errors="replace")
            warnings.append(
                ExtractionWarning(
                    code="LOSSY_DECODING",
                    message="Text document contained invalid UTF-8 bytes; decoded with replacements.",
                )
            )

    if len(raw) > max_extracted_chars:
        raise PayloadTooLargeError(
            f"Text document exceeded maximum of {max_extracted_chars} characters."
        )
    content_hash = sha256_bytes(file_bytes)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
    blocks: list[ExtractedBlock] = []
    section_stack: list[str] = []
    char_cursor = 0
    order = 1
    title: str | None = None

    for para in paragraphs:
        if para.startswith("#"):
            m = re.match(r"^(#{1,6})\s+(.+)$", para.splitlines()[0])
            if m:
                level = len(m.group(1))
                heading_text = normalize_text(m.group(2))
                if title is None:
                    title = heading_text
                if level == 1:
                    section_stack = [heading_text]
                elif len(section_stack) >= level:
                    section_stack = [*section_stack[: level - 1], heading_text]
                else:
                    section_stack.append(heading_text)
                blocks.append(
                    ExtractedBlock(
                        element_type="heading",
                        text=heading_text,
                        page_number=1,
                        section_path=list(section_stack),
                        reading_order=order,
                        char_start=char_cursor,
                        char_end=char_cursor + len(heading_text),
                        extraction_method="markdown_native",
                    )
                )
                char_cursor += len(heading_text) + 1
                order += 1
                remainder = "\n".join(para.splitlines()[1:]).strip()
                if not remainder:
                    continue
                para = remainder
        normalized = normalize_text(para)
        if not normalized:
            continue
        blocks.append(
            ExtractedBlock(
                element_type="paragraph",
                text=normalized,
                page_number=1,
                section_path=list(section_stack),
                reading_order=order,
                char_start=char_cursor,
                char_end=char_cursor + len(normalized),
                extraction_method="text_native",
            )
        )
        char_cursor += len(normalized) + 1
        order += 1

    status = (
        ExtractionStatus.PARTIAL
        if not blocks
        else (ExtractionStatus.SUCCEEDED_WITH_WARNINGS if warnings else ExtractionStatus.SUCCEEDED)
    )
    return ExtractedDocument(
        source_type=SourceType.TEXT,
        logical_source_key=f"text:{uuid.uuid4().hex}",
        original_filename=filename,
        title=title or filename,
        content_hash=content_hash,
        raw_char_count=char_cursor,
        page_count=1,
        parser_name="text_markdown",
        parser_version="3.1.0",
        status=status,
        blocks=blocks,
        warnings=warnings,
    )
