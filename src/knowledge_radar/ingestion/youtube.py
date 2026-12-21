"""YouTube caption extraction with strict URL parsing, bounded timeouts, and segment/char caps."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qs, urlparse

from knowledge_radar.domain.enums import ExtractionStatus, SourceType
from knowledge_radar.domain.models import ExtractedBlock, ExtractedDocument, ExtractionWarning
from knowledge_radar.errors import ExtractionFailureError
from knowledge_radar.ingestion.utils import normalize_text, sha256_text
from knowledge_radar.web.safe_http import HTTPFetcher

YouTubeTranscriptApi: Any = None
try:
    from youtube_transcript_api import YouTubeTranscriptApi as _ImportedYouTubeTranscriptApi

    YouTubeTranscriptApi = _ImportedYouTubeTranscriptApi
except ImportError:
    YouTubeTranscriptApi = None

PARSER_NAME = "youtube_transcript_api"
PARSER_VERSION = "3.1.0"

_VIDEO_ID_RE = re.compile(r"^[0-9A-Za-z_-]{11}$")
_YOUTUBE_HOSTS = frozenset({"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"})
_MAX_SEGMENTS = 5000


def is_youtube_url(url: str) -> bool:
    """Strictly check parsed hostname so youtube.com inside another URL path/query is rejected."""
    return extract_video_id(url) is not None


def extract_video_id(url: str) -> str | None:
    cleaned = url.strip()
    if not cleaned:
        return None
    if _VIDEO_ID_RE.match(cleaned):
        return cleaned

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower().rstrip(".")
    candidate: str | None = None

    if host == "youtu.be":
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) == 1:
            candidate = parts[0]
    elif host in _YOUTUBE_HOSTS:
        if parsed.path == "/watch":
            values = parse_qs(parsed.query).get("v", [])
            if values:
                candidate = values[0]
        else:
            m = re.match(r"^/(?:embed|shorts|live|vi)/([0-9A-Za-z_-]{11})(?:/|$)", parsed.path)
            if m:
                candidate = m.group(1)

    if candidate and _VIDEO_ID_RE.match(candidate):
        return candidate
    return None


def _default_transcript_fetcher(
    video_id: str, preferred_languages: list[str]
) -> tuple[list[dict[str, Any]], str, bool]:
    """Fetch captions using youtube-transcript-api (isolated outside SafeHTTPClient)."""
    if YouTubeTranscriptApi is None:
        raise ExtractionFailureError("youtube-transcript-api is not installed.")
    api = YouTubeTranscriptApi()
    transcript_list = api.list(video_id)
    chosen = None
    try:
        chosen = transcript_list.find_manually_created_transcript(preferred_languages)
    except Exception:
        try:
            chosen = transcript_list.find_generated_transcript(preferred_languages)
        except Exception:
            for item in transcript_list:
                chosen = item
                break
    if chosen is None:
        raise ExtractionFailureError("No captions are available for this video.")
    fetched = chosen.fetch()
    raw_items = fetched.to_raw_data() if hasattr(fetched, "to_raw_data") else list(fetched)
    raw_segments: list[dict[str, Any]] = [
        dict(item)
        if isinstance(item, dict)
        else {
            "text": getattr(item, "text", ""),
            "start": getattr(item, "start", 0.0),
            "duration": getattr(item, "duration", 0.0),
        }
        for item in raw_items
    ]
    language = str(getattr(chosen, "language_code", "unknown"))
    is_generated = bool(getattr(chosen, "is_generated", False))
    return raw_segments, language, is_generated


def extract_youtube(
    url: str,
    *,
    preferred_languages: list[str] | None = None,
    http_client: HTTPFetcher | None = None,
    transcript_fetcher: Any = None,
    timeout_seconds: float = 20.0,
    max_segments: int = _MAX_SEGMENTS,
    max_extracted_chars: int = 2_000_000,
) -> ExtractedDocument:
    """Extract bounded caption transcript segments from a strictly validated YouTube URL."""
    video_id = extract_video_id(url)
    if not video_id:
        raise ExtractionFailureError(
            f"Could not extract a valid 11-character YouTube video ID from '{url}'."
        )

    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    languages = preferred_languages or ["en", "en-US", "en-GB"]
    warnings: list[ExtractionWarning] = []
    title: str | None = None
    channel: str | None = None

    if http_client is not None:
        try:
            oembed_url = f"https://www.youtube.com/oembed?url={canonical_url}&format=json"
            resp = http_client.get(oembed_url)
            if resp.status_code == 200:
                meta = json.loads(resp.body.decode("utf-8", errors="replace"))
                title = str(meta.get("title") or "").strip() or None
                channel = str(meta.get("author_name") or "").strip() or None
        except Exception as exc:
            warnings.append(
                ExtractionWarning(
                    code="OEMBED_UNAVAILABLE",
                    message=f"YouTube metadata lookup skipped: {exc}",
                )
            )

    fetcher = transcript_fetcher or _default_transcript_fetcher
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fetcher, video_id, languages)
    try:
        raw_segments, language, is_generated = future.result(timeout=max(0.1, timeout_seconds))
    except FuturesTimeoutError as exc:
        raise ExtractionFailureError(
            f"YouTube transcript fetch timed out after {timeout_seconds:.1f}s for '{video_id}'."
        ) from exc
    except ExtractionFailureError:
        raise
    except Exception as exc:
        raise ExtractionFailureError(
            f"No captions or transcript could be retrieved for video '{video_id}': {exc}. "
            "Note: audio transcription (Whisper) is not enabled."
        ) from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if is_generated:
        warnings.append(
            ExtractionWarning(
                code="AUTO_GENERATED_CAPTIONS",
                message=(
                    f"Transcript uses auto-generated captions (language='{language}'); "
                    "expect potential transcription errors."
                ),
            )
        )
    if language not in languages and language != "unknown":
        warnings.append(
            ExtractionWarning(
                code="NON_PREFERRED_LANGUAGE",
                message=f"Preferred languages unavailable; used transcript language '{language}'.",
            )
        )

    blocks: list[ExtractedBlock] = []
    transcript_pieces: list[str] = []
    char_cursor = 0
    order = 1
    method = "youtube_auto_captions" if is_generated else "youtube_captions"
    truncated = False

    for seg in raw_segments:
        if len(blocks) >= max_segments:
            truncated = True
            break
        txt = normalize_text(str(seg.get("text", "")))
        if not txt:
            continue
        if char_cursor + len(txt) + 1 > max_extracted_chars:
            truncated = True
            break
        start_sec = round(float(seg.get("start", 0.0)), 2)
        dur_sec = round(max(0.0, float(seg.get("duration", 0.0))), 2)
        end_sec = round(start_sec + dur_sec, 2)
        transcript_pieces.append(f"{start_sec}:{txt}")
        blocks.append(
            ExtractedBlock(
                element_type="transcript",
                text=txt,
                page_number=None,
                reading_order=order,
                start_time_seconds=start_sec,
                end_time_seconds=end_sec,
                char_start=char_cursor,
                char_end=char_cursor + len(txt),
                extraction_method=method,
            )
        )
        char_cursor += len(txt) + 1
        order += 1

    if truncated:
        warnings.append(
            ExtractionWarning(
                code="TRANSCRIPT_TRUNCATED",
                message=(
                    f"Transcript exceeded safety cap (segments={max_segments}, "
                    f"chars={max_extracted_chars}) and was truncated."
                ),
            )
        )

    if not blocks:
        raise ExtractionFailureError(f"Video '{video_id}' returned an empty transcript.")

    content_hash = sha256_text(
        f"{video_id}|{language}|{is_generated}|" + "\n".join(transcript_pieces)
    )
    return ExtractedDocument(
        source_type=SourceType.YOUTUBE,
        logical_source_key=f"youtube:{video_id}",
        canonical_url=canonical_url,
        title=title or f"YouTube Video ({video_id})",
        content_hash=content_hash,
        raw_char_count=char_cursor,
        page_count=None,
        parser_name=PARSER_NAME,
        parser_version=PARSER_VERSION,
        status=ExtractionStatus.SUCCEEDED_WITH_WARNINGS if warnings else ExtractionStatus.SUCCEEDED,
        blocks=blocks,
        warnings=warnings,
        metadata={
            "video_id": video_id,
            "channel": channel,
            "language": language,
            "is_auto_generated": is_generated,
            "truncated": truncated,
        },
        fetched_at=datetime.now(UTC).isoformat(),
    )
