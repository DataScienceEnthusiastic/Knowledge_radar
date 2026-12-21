"""Structure-aware, token-bounded chunking with provenance and table header repetition."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from tokenizers import Tokenizer

from knowledge_radar.domain.models import (
    ExtractedBlock,
    ExtractedDocument,
    ExtractionWarning,
    Provenance,
)
from knowledge_radar.errors import DependencyUnavailableError
from knowledge_radar.ingestion.utils import sha256_text

_ABBREVIATIONS = (
    "Dr.",
    "Mr.",
    "Mrs.",
    "Ms.",
    "Prof.",
    "Inc.",
    "Ltd.",
    "Corp.",
    "Fig.",
    "Tab.",
    "Eq.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "U.S.",
    "U.K.",
    "No.",
    "Vol.",
    "Sec.",
    "Jan.",
    "Feb.",
    "Mar.",
    "Apr.",
    "Jun.",
    "Jul.",
    "Aug.",
    "Sep.",
    "Sept.",
    "Oct.",
    "Nov.",
    "Dec.",
)

_TOKEN_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class TokenCounter(Protocol):
    name: str
    is_approximate: bool

    def count(self, text: str) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: list[int]) -> str: ...


class RegexTokenCounter:
    """Approximate word/punctuation counter; never claimed as exact model tokenization."""

    name = "regex_word_punct_approx"
    is_approximate = True

    def count(self, text: str) -> int:
        return len(_TOKEN_WORD_RE.findall(text))

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError("RegexTokenCounter does not produce reversible token IDs.")

    def decode(self, token_ids: list[int]) -> str:
        raise NotImplementedError("RegexTokenCounter does not produce reversible token IDs.")


class HFTokenizerCounter:
    """Exact token counter backed by a HuggingFace tokenizers.json file."""

    is_approximate = False

    def __init__(self, tokenizer: Tokenizer, name: str) -> None:
        self._tokenizer = tokenizer
        self.name = name

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def decode(self, token_ids: list[int]) -> str:
        return str(self._tokenizer.decode(token_ids, skip_special_tokens=True))


@lru_cache(maxsize=8)
def _load_tokenizer_cached(model_name: str, cache_dir: str | None) -> HFTokenizerCounter | None:
    search_roots: list[Path] = []
    if cache_dir:
        search_roots.append(Path(cache_dir))
    search_roots.append(Path(tempfile.gettempdir()) / "fastembed_cache")

    model_slug = model_name.split("/")[-1].lower()
    for root in search_roots:
        if not root.exists():
            continue
        for tok_path in root.rglob("tokenizer.json"):
            if model_slug in str(tok_path).lower():
                tokenizer = Tokenizer.from_file(str(tok_path))
                return HFTokenizerCounter(tokenizer, name=f"hf:{model_name}")
    return None


def resolve_token_counter(
    model_name: str = "BAAI/bge-small-en-v1.5",
    cache_dir: str | None = None,
    *,
    allow_approximate: bool = True,
) -> tuple[TokenCounter, ExtractionWarning | None]:
    """Load the embedding model's exact tokenizer or explicitly warn/fail if missing."""
    loaded = _load_tokenizer_cached(model_name, cache_dir)
    if loaded is not None:
        return loaded, None
    if not allow_approximate:
        raise DependencyUnavailableError(
            f"Tokenizer for embedding model '{model_name}' not found in cache '{cache_dir or 'default'}'."
        )
    warning = ExtractionWarning(
        code="APPROXIMATE_TOKENIZER",
        message=(
            f"Exact tokenizer for '{model_name}' was not found in cache "
            f"'{cache_dir or 'default'}'; chunk token counts are approximate."
        ),
    )
    return RegexTokenCounter(), warning


def load_fastembed_tokenizer(
    model_name: str = "BAAI/bge-small-en-v1.5",
    cache_dir: str | None = None,
) -> TokenCounter:
    """Return the cached HF tokenizer when present, otherwise approximate regex counter."""
    counter, _warning = resolve_token_counter(model_name, cache_dir, allow_approximate=True)
    return counter


@dataclass(frozen=True)
class DraftChunk:
    chunk_index: int
    text: str
    token_count: int
    content_hash: str
    provenance: Provenance


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking decimals, abbreviations, or version numbers."""
    if not text.strip():
        return []
    placeholder_map: list[tuple[str, str]] = []
    protected = text
    for idx, abbr in enumerate(_ABBREVIATIONS):
        token = f"\x00A{idx}\x00"
        if abbr in protected:
            protected = protected.replace(abbr, token)
            placeholder_map.append((token, abbr))
    # Protect decimal numbers and version strings like 3.14 or 2.4.1.
    protected = re.sub(r"(\d)\.(\d)", "\\1\x00DOT\x00\\2", protected)
    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", protected)
    sentences: list[str] = []
    for part in raw_parts:
        restored = part.replace("\x00DOT\x00", ".")
        for token, abbr in placeholder_map:
            restored = restored.replace(token, abbr)
        cleaned = restored.strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences


def _hard_split_text(text: str, max_tokens: int, counter: TokenCounter) -> list[str]:
    if counter.count(text) <= max_tokens:
        return [text]
    if isinstance(counter, HFTokenizerCounter):
        ids = counter.encode(text)
        pieces: list[str] = []
        for start in range(0, len(ids), max_tokens):
            piece = counter.decode(ids[start : start + max_tokens]).strip()
            if piece:
                # Re-check in case decode merges tokens slightly differently.
                if counter.count(piece) > max_tokens:
                    mid = max(1, len(piece) // 2)
                    pieces.extend(_hard_split_text(piece[:mid].strip(), max_tokens, counter))
                    pieces.extend(_hard_split_text(piece[mid:].strip(), max_tokens, counter))
                else:
                    pieces.append(piece)
        return pieces

    words = text.split()
    if len(words) <= 1:
        # Single giant token/string: split by characters proportionally.
        total = max(1, counter.count(text))
        step = max(1, int(len(text) * (max_tokens / total) * 0.9))
        out: list[str] = []
        cursor = 0
        while cursor < len(text):
            end = min(len(text), cursor + step)
            segment = text[cursor:end].strip()
            while segment and counter.count(segment) > max_tokens and len(segment) > 1:
                end = cursor + max(1, (end - cursor) // 2)
                segment = text[cursor:end].strip()
            if segment:
                out.append(segment)
            cursor = end
        return out

    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if current and counter.count(candidate) > max_tokens:
            chunks.append(" ".join(current))
            current = [word]
            if counter.count(word) > max_tokens:
                chunks.extend(_hard_split_text(word, max_tokens, counter))
                current = []
        else:
            current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _chunk_table_block(
    block: ExtractedBlock,
    *,
    target_tokens: int,
    max_tokens: int,
    counter: TokenCounter,
) -> list[str]:
    headers = block.table_headers
    rows = block.table_rows
    if not headers and not rows:
        return _hard_split_text(block.text, max_tokens, counter)

    header_label = f"Columns: {', '.join(headers)}" if headers else "Table"
    if block.section_path:
        header_label = f"Section: {' > '.join(block.section_path)}\n{header_label}"
    if block.table_id:
        header_label = (
            f"Table [{block.table_id}]"
            + (f" (Page {block.page_number})" if block.page_number else "")
            + f"\n{header_label}"
        )

    formatted_rows: list[str] = []
    for r_idx, row in enumerate(rows, start=1):
        if headers:
            pairs = [
                f"{headers[c_idx]}: {val}" for c_idx, val in enumerate(row) if c_idx < len(headers)
            ]
            formatted_rows.append(f"Row {r_idx}: {' | '.join(pairs)}")
        else:
            formatted_rows.append(f"Row {r_idx}: {' | '.join(row)}")

    if not formatted_rows:
        return _hard_split_text(header_label, max_tokens, counter)

    chunks: list[str] = []
    current_rows: list[str] = []
    for row_line in formatted_rows:
        candidate_rows = [*current_rows, row_line]
        candidate_text = f"{header_label}\n" + "\n".join(candidate_rows)
        if current_rows and counter.count(candidate_text) > target_tokens:
            chunks.append(f"{header_label}\n" + "\n".join(current_rows))
            current_rows = [row_line]
            single_candidate = f"{header_label}\n{row_line}"
            if counter.count(single_candidate) > max_tokens:
                chunks.extend(_hard_split_text(single_candidate, max_tokens, counter))
                current_rows = []
        elif counter.count(candidate_text) > max_tokens:
            chunks.extend(_hard_split_text(candidate_text, max_tokens, counter))
            current_rows = []
        else:
            current_rows = candidate_rows
    if current_rows:
        final_text = f"{header_label}\n" + "\n".join(current_rows)
        chunks.extend(_hard_split_text(final_text, max_tokens, counter))
    return chunks


def _build_source_label(doc: ExtractedDocument) -> str:
    if doc.title and doc.title.strip():
        return doc.title.strip()
    if doc.original_filename:
        return doc.original_filename
    if doc.canonical_url:
        return doc.canonical_url
    return doc.logical_source_key


def _union_bbox(
    boxes: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float] | None:
    if not boxes:
        return None
    return (
        round(min(b[0] for b in boxes), 2),
        round(min(b[1] for b in boxes), 2),
        round(max(b[2] for b in boxes), 2),
        round(max(b[3] for b in boxes), 2),
    )


def chunk_document(
    extracted: ExtractedDocument,
    *,
    document_id: str,
    document_version_id: str,
    target_tokens: int = 550,
    max_tokens: int = 700,
    overlap_tokens: int = 80,
    max_chunks: int = 2000,
    token_counter: TokenCounter | None = None,
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    cache_dir: str | None = None,
) -> list[DraftChunk]:
    """Chunk an ExtractedDocument into token-bounded chunks preserving bbox, links, and offset quality."""
    counter = token_counter or load_fastembed_tokenizer(
        model_name=embedding_model, cache_dir=cache_dir
    )
    source_label = _build_source_label(extracted)
    drafts: list[DraftChunk] = []

    def emit(
        text: str,
        block: ExtractedBlock,
        char_start: int,
        char_end: int,
        *,
        offset_quality: str = "exact",
        bbox: tuple[float, float, float, float] | None = None,
        link_targets: list[str] | None = None,
    ) -> None:
        cleaned = text.strip()
        if not cleaned or len(drafts) >= max_chunks:
            return
        tok_count = counter.count(cleaned)
        if tok_count == 0:
            return
        if tok_count > max_tokens:
            for part in _hard_split_text(cleaned, max_tokens, counter):
                emit(
                    part,
                    block,
                    char_start,
                    char_end,
                    offset_quality="approximate",
                    bbox=bbox or block.bbox,
                    link_targets=link_targets,
                )
            return
        dedup_links: list[str] = []
        seen_links: set[str] = set()
        for url in link_targets if link_targets is not None else block.link_targets:
            if url not in seen_links:
                seen_links.add(url)
                dedup_links.append(url)
        provenance = Provenance(
            document_id=document_id,
            document_version_id=document_version_id,
            source_type=extracted.source_type,
            source_label=source_label,
            original_filename=extracted.original_filename,
            canonical_url=extracted.canonical_url,
            page_number=block.page_number,
            section_path=list(block.section_path),
            table_id=block.table_id,
            figure_id=block.figure_id,
            start_time_seconds=block.start_time_seconds,
            end_time_seconds=block.end_time_seconds,
            char_start=char_start,
            char_end=char_end,
            parser_name=extracted.parser_name,
            parser_version=extracted.parser_version,
            extraction_method=block.extraction_method,
            ocr_confidence=block.ocr_confidence,
            published_at=extracted.published_at,
            modified_at=extracted.modified_at,
            fetched_at=extracted.fetched_at,
            bbox=bbox if bbox is not None else block.bbox,
            link_targets=dedup_links[:20],
            offset_quality=offset_quality,
        )
        drafts.append(
            DraftChunk(
                chunk_index=len(drafts) + 1,
                text=cleaned,
                token_count=tok_count,
                content_hash=sha256_text(cleaned),
                provenance=provenance,
            )
        )

    pending_segments: list[tuple[str, ExtractedBlock, int, int]] = []
    pending_tokens = 0
    pending_has_overlap = False
    current_group_key: tuple[int | None, tuple[str, ...]] | None = None

    def flush_pending(*, keep_overlap: bool) -> None:
        nonlocal pending_segments, pending_tokens, pending_has_overlap
        if not pending_segments:
            return
        combined_text = "\n".join(seg[0] for seg in pending_segments).strip()
        first_block = pending_segments[0][1]
        char_start = pending_segments[0][2]
        char_end = pending_segments[-1][3]
        boxes = [seg[1].bbox for seg in pending_segments if seg[1].bbox is not None]
        links = [u for seg in pending_segments for u in seg[1].link_targets]
        emit(
            combined_text,
            first_block,
            char_start,
            char_end,
            offset_quality="approximate" if pending_has_overlap else "exact",
            bbox=_union_bbox(boxes),
            link_targets=links,
        )

        if not keep_overlap or overlap_tokens <= 0:
            pending_segments = []
            pending_tokens = 0
            pending_has_overlap = False
            return

        overlap_list: list[tuple[str, ExtractedBlock, int, int]] = []
        overlap_count = 0
        for seg in reversed(pending_segments):
            seg_tokens = counter.count(seg[0])
            if overlap_list and overlap_count + seg_tokens > overlap_tokens:
                break
            if seg_tokens > overlap_tokens and not overlap_list:
                words = seg[0].split()
                tail_words: list[str] = []
                tail_count = 0
                for word in reversed(words):
                    word_tokens = counter.count(word)
                    if tail_count + word_tokens > overlap_tokens:
                        break
                    tail_words.append(word)
                    tail_count += word_tokens
                if tail_words:
                    tail_text = " ".join(reversed(tail_words))
                    overlap_list.append(
                        (tail_text, seg[1], max(seg[2], seg[3] - len(tail_text)), seg[3])
                    )
                    overlap_count += tail_count
                break
            overlap_list.append(seg)
            overlap_count += seg_tokens
        overlap_list.reverse()
        pending_segments = overlap_list
        pending_tokens = overlap_count
        pending_has_overlap = bool(overlap_list)

    def flush_transcript() -> None:
        first_block = pending_segments[0][1]
        last_block = pending_segments[-1][1]
        merged_block = first_block.model_copy(
            update={"end_time_seconds": last_block.end_time_seconds}
        )
        combined_text = " ".join(seg[0] for seg in pending_segments).strip()
        emit(
            combined_text,
            merged_block,
            pending_segments[0][2],
            pending_segments[-1][3],
            offset_quality="approximate" if pending_has_overlap else "exact",
        )

    for block in extracted.blocks:
        if len(drafts) >= max_chunks:
            break
        text = block.text.strip()
        if not text:
            continue

        if block.element_type == "table":
            flush_pending(keep_overlap=False)
            current_group_key = None
            table_chunks = _chunk_table_block(
                block,
                target_tokens=target_tokens,
                max_tokens=max_tokens,
                counter=counter,
            )
            table_offset_quality = "approximate" if len(table_chunks) > 1 else "exact"
            for table_chunk in table_chunks:
                emit(
                    table_chunk,
                    block,
                    block.char_start,
                    block.char_end,
                    offset_quality=table_offset_quality,
                    bbox=block.bbox,
                    link_targets=block.link_targets,
                )
            continue

        if block.element_type == "transcript":
            group_key = (block.page_number, tuple(block.section_path))
            if current_group_key != group_key and pending_segments:
                flush_pending(keep_overlap=False)
            current_group_key = group_key
            seg_tokens = counter.count(text)
            if pending_segments and pending_tokens + seg_tokens > target_tokens:
                flush_transcript()
                tail: list[tuple[str, ExtractedBlock, int, int]] = []
                tail_tokens = 0
                for seg in reversed(pending_segments):
                    segment_tokens = counter.count(seg[0])
                    if tail and tail_tokens + segment_tokens > overlap_tokens:
                        break
                    tail.append(seg)
                    tail_tokens += segment_tokens
                tail.reverse()
                pending_segments = tail
                pending_tokens = tail_tokens
                pending_has_overlap = bool(tail)
            pending_segments.append((text, block, block.char_start, block.char_end))
            pending_tokens += seg_tokens
            continue

        group_key = (block.page_number, tuple(block.section_path))
        if current_group_key is not None and current_group_key != group_key and pending_segments:
            flush_pending(keep_overlap=False)
        current_group_key = group_key

        if block.element_type == "code" or block.element_type == "heading":
            units = [text]
        else:
            units = split_sentences(text) or [text]

        offset = block.char_start
        for unit in units:
            unit_tokens = counter.count(unit)
            unit_start = offset
            unit_end = min(block.char_end or (offset + len(unit)), offset + len(unit))
            offset = unit_end + 1

            if unit_tokens > max_tokens:
                flush_pending(keep_overlap=False)
                for piece in _hard_split_text(unit, max_tokens, counter):
                    emit(
                        piece,
                        block,
                        unit_start,
                        unit_end,
                        offset_quality="approximate",
                        bbox=block.bbox,
                        link_targets=block.link_targets,
                    )
                continue

            if pending_segments and pending_tokens + unit_tokens > target_tokens:
                flush_pending(keep_overlap=True)
                if pending_tokens + unit_tokens > max_tokens:
                    flush_pending(keep_overlap=False)

            pending_segments.append((unit, block, unit_start, unit_end))
            pending_tokens += unit_tokens

    if pending_segments and pending_segments[0][1].element_type == "transcript":
        flush_transcript()
    else:
        flush_pending(keep_overlap=False)

    return drafts
