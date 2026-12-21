"""Layout-aware PDF extraction with bboxes, link targets, merged OCR, and bounded timeouts."""

from __future__ import annotations

import io
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any
from urllib.parse import urlparse

import pymupdf
from PIL import Image

from knowledge_radar.domain.enums import ExtractionStatus, SourceType
from knowledge_radar.domain.models import ExtractedBlock, ExtractedDocument, ExtractionWarning
from knowledge_radar.errors import ExtractionFailureError, PayloadTooLargeError
from knowledge_radar.ingestion.utils import (
    HAS_PYTESSERACT,
    normalize_text,
    pytesseract,
    sha256_bytes,
)

PARSER_NAME = "pymupdf"
PARSER_VERSION = "3.1.0"


def _bbox_containment_ratio(
    inner: tuple[float, float, float, float],
    outer: tuple[float, float, float, float],
) -> float:
    ix0 = max(inner[0], outer[0])
    iy0 = max(inner[1], outer[1])
    ix1 = min(inner[2], outer[2])
    iy1 = min(inner[3], outer[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter_area = (ix1 - ix0) * (iy1 - iy0)
    inner_area = max(1.0, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter_area / inner_area


def _order_blocks_reading_order(
    blocks: list[dict[str, Any]],
    page_width: float,
) -> list[dict[str, Any]]:
    """Order blocks top-to-bottom per column when a page uses a clear two-column layout."""
    text_blocks = [b for b in blocks if b.get("type") == 0]
    if len(text_blocks) < 4 or page_width <= 0:
        return sorted(
            blocks,
            key=lambda b: (
                round(b.get("bbox", [0, 0, 0, 0])[1], 1),
                b.get("bbox", [0, 0, 0, 0])[0],
            ),
        )

    mid = page_width / 2.0
    left_blocks: list[dict[str, Any]] = []
    right_blocks: list[dict[str, Any]] = []
    spanning_blocks: list[dict[str, Any]] = []

    for b in text_blocks:
        x0, _y0, x1, _y1 = b.get("bbox", (0.0, 0.0, 0.0, 0.0))
        width = x1 - x0
        if width > page_width * 0.62:
            spanning_blocks.append(b)
        elif x1 <= mid + page_width * 0.06:
            left_blocks.append(b)
        elif x0 >= mid - page_width * 0.06:
            right_blocks.append(b)
        else:
            spanning_blocks.append(b)

    has_two_columns = len(left_blocks) >= 2 and len(right_blocks) >= 2
    if not has_two_columns:
        return sorted(
            blocks,
            key=lambda b: (
                round(b.get("bbox", [0, 0, 0, 0])[1], 1),
                b.get("bbox", [0, 0, 0, 0])[0],
            ),
        )

    other_blocks = [b for b in blocks if b.get("type") != 0]
    top_span = sorted(
        [
            b
            for b in spanning_blocks
            if b.get("bbox", (0, 0, 0, 0))[1] < min(lb["bbox"][1] for lb in left_blocks)
        ],
        key=lambda b: b["bbox"][1],
    )
    bottom_span = [b for b in spanning_blocks if b not in top_span]
    bottom_span.sort(key=lambda b: b["bbox"][1])
    left_blocks.sort(key=lambda b: b["bbox"][1])
    right_blocks.sort(key=lambda b: b["bbox"][1])
    other_blocks.sort(key=lambda b: b.get("bbox", (0, 0, 0, 0))[1])
    return [*top_span, *left_blocks, *right_blocks, *bottom_span, *other_blocks]


def _extract_page_links(page: Any) -> list[tuple[tuple[float, float, float, float], str]]:
    out: list[tuple[tuple[float, float, float, float], str]] = []
    if not hasattr(page, "get_links"):
        return out
    for link in page.get_links() or []:
        uri = str(link.get("uri") or "").strip()
        rect = link.get("from")
        if not uri or rect is None:
            continue
        parsed = urlparse(uri)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            continue
        bbox = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
        out.append((bbox, uri))
    return out


def _links_for_bbox(
    bbox: tuple[float, float, float, float],
    page_links: list[tuple[tuple[float, float, float, float], str]],
) -> list[str]:
    matched: list[str] = []
    seen: set[str] = set()
    for link_box, uri in page_links:
        if uri in seen:
            continue
        if (
            _bbox_containment_ratio(link_box, bbox) > 0.1
            or _bbox_containment_ratio(bbox, link_box) > 0.1
        ):
            seen.add(uri)
            matched.append(uri)
    return matched[:20]


def _run_with_timeout(fn: Any, timeout_seconds: float) -> Any:
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=max(0.1, timeout_seconds))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _ocr_page_with_confidence(
    png_bytes: bytes,
    *,
    ocr_languages: str,
) -> tuple[str, float | None]:
    if not HAS_PYTESSERACT or pytesseract is None:
        return "", None
    img = Image.open(io.BytesIO(png_bytes))
    data = pytesseract.image_to_data(img, lang=ocr_languages, output_type=pytesseract.Output.DICT)
    lines: dict[int, list[str]] = {}
    confidences: list[float] = []
    for idx, raw_word in enumerate(data.get("text", [])):
        word = str(raw_word).strip()
        if not word:
            continue
        conf_raw = data.get("conf", [])[idx]
        try:
            conf_val = float(conf_raw)
        except (TypeError, ValueError):
            conf_val = -1.0
        if conf_val >= 0:
            confidences.append(conf_val / 100.0)
        line_key = int(data.get("block_num", [0])[idx]) * 10_000 + int(
            data.get("line_num", [0])[idx]
        )
        lines.setdefault(line_key, []).append(word)
    text = "\n".join(" ".join(words) for _k, words in sorted(lines.items())).strip()
    mean_conf = round(sum(confidences) / len(confidences), 4) if confidences else None
    return text, mean_conf


def extract_pdf(
    file_bytes: bytes,
    *,
    filename: str = "document.pdf",
    max_pages: int = 200,
    max_extracted_chars: int = 2_000_000,
    timeout_seconds: float = 60.0,
    ocr_timeout_seconds: float = 20.0,
    ocr_languages: str = "eng",
    ocr_scanned_text_threshold: int = 60,
    ocr_image_area_ratio_threshold: float = 0.35,
    ocr_dpi: int = 200,
) -> ExtractedDocument:
    """Extract structured blocks, tables, bboxes, links, and merged OCR from a PDF."""
    if not file_bytes.startswith(b"%PDF-"):
        raise ExtractionFailureError("Invalid PDF header bytes.")

    deadline = time.monotonic() + timeout_seconds
    content_hash = sha256_bytes(file_bytes)
    warnings: list[ExtractionWarning] = []
    blocks: list[ExtractedBlock] = []
    ocr_used = False

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ExtractionFailureError(f"Failed to open PDF document: {exc}") from exc

    try:
        total_pages = len(doc)
        if total_pages > max_pages:
            raise PayloadTooLargeError(
                f"PDF has {total_pages} pages, exceeding limit of {max_pages}."
            )
        pdf_meta = doc.metadata or {}
        title = (pdf_meta.get("title") or "").strip() or None

        doc_font_sizes: list[float] = []
        for page_idx in range(total_pages):
            if time.monotonic() > deadline:
                raise ExtractionFailureError("PDF parsing exceeded time limit.")
            page = doc[page_idx]
            page_dict = page.get_text("dict")
            for b in page_dict.get("blocks", []):
                if b.get("type") != 0:
                    continue
                for line in b.get("lines", []):
                    for span in line.get("spans", []):
                        if span.get("text", "").strip():
                            doc_font_sizes.append(float(span.get("size", 10.0)))
        doc_median_font = (
            sorted(doc_font_sizes)[len(doc_font_sizes) // 2] if doc_font_sizes else 10.0
        )

        section_stack: list[str] = []
        char_cursor = 0
        reading_order = 1

        def _check_char_cap(next_cursor: int) -> None:
            if next_cursor > max_extracted_chars:
                raise PayloadTooLargeError(
                    f"Extracted text exceeded maximum of {max_extracted_chars} characters."
                )

        for page_idx in range(total_pages):
            if time.monotonic() > deadline:
                raise ExtractionFailureError("PDF parsing exceeded time limit.")
            page_num = page_idx + 1
            page = doc[page_idx]
            page_w = float(page.rect.width or 1.0)
            page_h = float(page.rect.height or 1.0)
            page_area = max(1.0, page_w * page_h)
            page_links = _extract_page_links(page)

            raw_text = page.get_text("text").strip()
            page_dict = page.get_text("dict")
            raw_blocks = page_dict.get("blocks", [])
            page_native_fingerprints: set[str] = set()

            image_area = 0.0
            for b in raw_blocks:
                if b.get("type") == 1:
                    bx0, by0, bx1, by1 = b.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    image_area += max(0.0, (bx1 - bx0) * (by1 - by0))
            image_ratio = image_area / page_area

            # Extract tables first so overlapping native text is deduplicated and never destroyed by OCR.
            table_bboxes: list[tuple[float, float, float, float]] = []
            if hasattr(page, "find_tables"):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ExtractionFailureError("PDF parsing exceeded time limit.")
                try:
                    found_tables = _run_with_timeout(
                        lambda p=page: p.find_tables().tables,
                        timeout_seconds=min(remaining, ocr_timeout_seconds),
                    )
                except FuturesTimeoutError:
                    found_tables = []
                    warnings.append(
                        ExtractionWarning(
                            code="TABLE_EXTRACTION_TIMEOUT",
                            message=f"Table detection timed out on page {page_num}.",
                            page_number=page_num,
                        )
                    )
                except Exception as exc:
                    found_tables = []
                    warnings.append(
                        ExtractionWarning(
                            code="TABLE_EXTRACTION_FAILED",
                            message=f"Table detection failed on page {page_num}: {exc}",
                            page_number=page_num,
                        )
                    )
                for tab_idx, tab in enumerate(found_tables, start=1):
                    raw_table = tab.extract()
                    if not raw_table:
                        continue
                    headers = [normalize_text(str(c or "")) for c in raw_table[0]]
                    rows = [[normalize_text(str(c or "")) for c in row] for row in raw_table[1:]]
                    if not any(headers) and not rows:
                        continue
                    raw_tb = tab.bbox
                    tb_box = (
                        float(raw_tb[0]),
                        float(raw_tb[1]),
                        float(raw_tb[2]),
                        float(raw_tb[3]),
                    )
                    table_bboxes.append(tb_box)
                    tbl_id = f"p{page_num}_t{tab_idx}"
                    table_lines = [", ".join(headers), *[" | ".join(row) for row in rows]]
                    table_text = "\n".join(table_lines)
                    _check_char_cap(char_cursor + len(table_text) + 1)
                    blocks.append(
                        ExtractedBlock(
                            element_type="table",
                            text=table_text,
                            page_number=page_num,
                            section_path=list(section_stack),
                            reading_order=reading_order,
                            table_id=tbl_id,
                            table_headers=headers,
                            table_rows=rows,
                            char_start=char_cursor,
                            char_end=char_cursor + len(table_text),
                            extraction_method="pymupdf_table_finder",
                            bbox=(
                                round(tb_box[0], 2),
                                round(tb_box[1], 2),
                                round(tb_box[2], 2),
                                round(tb_box[3], 2),
                            ),
                            link_targets=_links_for_bbox(tb_box, page_links),
                        )
                    )
                    page_native_fingerprints.add(re.sub(r"\s+", " ", table_text.lower()))
                    char_cursor += len(table_text) + 1
                    reading_order += 1

            ordered_blocks = _order_blocks_reading_order(raw_blocks, page_w)
            for b in ordered_blocks:
                if b.get("type") != 0:
                    continue
                raw_bbox = b.get("bbox", (0.0, 0.0, 0.0, 0.0))
                bbox = (
                    float(raw_bbox[0]),
                    float(raw_bbox[1]),
                    float(raw_bbox[2]),
                    float(raw_bbox[3]),
                )
                if any(_bbox_containment_ratio(bbox, tb) >= 0.60 for tb in table_bboxes):
                    continue

                lines: list[str] = []
                max_font = 0.0
                bold_chars = 0
                total_chars = 0
                for line in b.get("lines", []):
                    parts: list[str] = []
                    for span in line.get("spans", []):
                        stxt = str(span.get("text", ""))
                        if not stxt.strip():
                            continue
                        parts.append(stxt)
                        max_font = max(max_font, float(span.get("size", 0.0)))
                        total_chars += len(stxt.strip())
                        if (int(span.get("flags", 0)) & 16) or "bold" in str(
                            span.get("font", "")
                        ).lower():
                            bold_chars += len(stxt.strip())
                    if parts:
                        lines.append("".join(parts))

                normalized = normalize_text("\n".join(lines))
                if not normalized:
                    continue

                numbered = bool(re.match(r"^\d+(?:\.\d+)*\s+[A-Z]", normalized))
                mostly_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.85
                is_heading = (
                    len(normalized) <= 140
                    and not normalized.endswith((".", ",", ";"))
                    and (
                        max_font >= doc_median_font * 1.18
                        or (numbered and (mostly_bold or max_font >= doc_median_font * 1.05))
                    )
                )
                elem_type = "paragraph"
                if is_heading:
                    elem_type = "heading"
                    clean_h = re.sub(r"\s+", " ", normalized)
                    if max_font >= doc_median_font * 1.35:
                        section_stack = [clean_h]
                    elif len(section_stack) >= 2:
                        section_stack = [section_stack[0], clean_h]
                    else:
                        section_stack.append(clean_h)
                elif re.match(r"^(\d+[\.\)]|[\u2022\-\*])\s+", normalized):
                    elem_type = "list"

                _check_char_cap(char_cursor + len(normalized) + 1)
                blocks.append(
                    ExtractedBlock(
                        element_type=elem_type,
                        text=normalized,
                        page_number=page_num,
                        section_path=list(section_stack),
                        reading_order=reading_order,
                        char_start=char_cursor,
                        char_end=char_cursor + len(normalized),
                        extraction_method="pymupdf_native",
                        bbox=(
                            round(bbox[0], 2),
                            round(bbox[1], 2),
                            round(bbox[2], 2),
                            round(bbox[3], 2),
                        ),
                        link_targets=_links_for_bbox(bbox, page_links),
                    )
                )
                page_native_fingerprints.add(re.sub(r"\s+", " ", normalized.lower()))
                char_cursor += len(normalized) + 1
                reading_order += 1

            # Merge OCR supplemental text instead of discarding extracted native text/tables.
            needs_ocr = (len(raw_text) < ocr_scanned_text_threshold) or (
                image_ratio >= ocr_image_area_ratio_threshold
            )
            if needs_ocr:
                if HAS_PYTESSERACT:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ExtractionFailureError("PDF parsing exceeded time limit.")
                    try:
                        pix_bytes = page.get_pixmap(dpi=ocr_dpi).tobytes("png")
                        ocr_text, ocr_conf = _run_with_timeout(
                            lambda b=pix_bytes: _ocr_page_with_confidence(
                                b, ocr_languages=ocr_languages
                            ),
                            timeout_seconds=min(remaining, ocr_timeout_seconds),
                        )
                        if ocr_text:
                            ocr_used = True
                            # Keep only OCR lines not already represented in native text/tables.
                            native_blob = " ".join(page_native_fingerprints)
                            novel_lines = [
                                ln.strip()
                                for ln in ocr_text.splitlines()
                                if ln.strip() and re.sub(r"\s+", " ", ln.lower()) not in native_blob
                            ]
                            merged_ocr = normalize_text("\n".join(novel_lines))
                            if merged_ocr:
                                _check_char_cap(char_cursor + len(merged_ocr) + 1)
                                blocks.append(
                                    ExtractedBlock(
                                        element_type="paragraph",
                                        text=merged_ocr,
                                        page_number=page_num,
                                        section_path=list(section_stack),
                                        reading_order=reading_order,
                                        char_start=char_cursor,
                                        char_end=char_cursor + len(merged_ocr),
                                        extraction_method="ocr",
                                        ocr_confidence=ocr_conf,
                                        bbox=(0.0, 0.0, round(page_w, 2), round(page_h, 2)),
                                    )
                                )
                                char_cursor += len(merged_ocr) + 1
                                reading_order += 1
                            if ocr_conf is not None and ocr_conf < 0.65:
                                warnings.append(
                                    ExtractionWarning(
                                        code="LOW_OCR_CONFIDENCE",
                                        message=(
                                            f"Page {page_num} OCR confidence is low ({ocr_conf:.2f})."
                                        ),
                                        page_number=page_num,
                                    )
                                )
                    except FuturesTimeoutError:
                        warnings.append(
                            ExtractionWarning(
                                code="OCR_TIMEOUT",
                                message=f"OCR timed out on page {page_num}.",
                                page_number=page_num,
                            )
                        )
                    except Exception as exc:
                        warnings.append(
                            ExtractionWarning(
                                code="OCR_FAILED",
                                message=f"OCR failed on page {page_num}: {exc}",
                                page_number=page_num,
                            )
                        )
                else:
                    warnings.append(
                        ExtractionWarning(
                            code="OCR_UNAVAILABLE",
                            message=(
                                f"Page {page_num} appears scanned or image-heavy "
                                f"(text={len(raw_text)} chars, image_area={image_ratio:.0%}) "
                                "but Tesseract OCR is unavailable."
                            ),
                            page_number=page_num,
                        )
                    )

    finally:
        doc.close()

    status = ExtractionStatus.SUCCEEDED_WITH_WARNINGS if warnings else ExtractionStatus.SUCCEEDED
    if not blocks:
        status = ExtractionStatus.PARTIAL
        warnings.append(
            ExtractionWarning(
                code="NO_TEXT_EXTRACTED",
                message="PDF produced no extractable text or table content.",
            )
        )

    return ExtractedDocument(
        source_type=SourceType.PDF,
        logical_source_key=f"pdf:{uuid.uuid4().hex}",
        original_filename=filename,
        title=title or filename,
        content_hash=content_hash,
        raw_char_count=char_cursor,
        page_count=total_pages,
        parser_name=PARSER_NAME,
        parser_version=PARSER_VERSION,
        status=status,
        blocks=blocks,
        warnings=warnings,
        metadata={
            "page_count": total_pages,
            "author": pdf_meta.get("author"),
            "ocr_engine": "tesseract" if ocr_used else None,
            "ocr_languages": ocr_languages if ocr_used else None,
        },
    )
