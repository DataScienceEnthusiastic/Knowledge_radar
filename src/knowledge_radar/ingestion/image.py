"""Standalone image ingestion with local pixel checks, multi-frame warning, bounded OCR, and optional vision."""

from __future__ import annotations

import io
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError

from PIL import Image, ImageOps

from knowledge_radar.domain.enums import ExtractionStatus, SourceType
from knowledge_radar.domain.models import ExtractedBlock, ExtractedDocument, ExtractionWarning
from knowledge_radar.errors import ExtractionFailureError, PayloadTooLargeError
from knowledge_radar.ingestion.utils import (
    HAS_PYTESSERACT,
    normalize_text,
    pytesseract,
    sha256_bytes,
)

PARSER_NAME = "pillow_tesseract"
PARSER_VERSION = "3.1.0"


def _ocr_image_data(img: Image.Image, ocr_languages: str) -> tuple[str, float | None]:
    assert pytesseract is not None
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
        line_num = int(data.get("block_num", [0])[idx]) * 10_000 + int(
            data.get("line_num", [0])[idx]
        )
        lines.setdefault(line_num, []).append(word)
    ocr_text = normalize_text("\n".join(" ".join(words) for _k, words in sorted(lines.items())))
    ocr_conf = round(sum(confidences) / len(confidences), 4) if confidences else None
    return ocr_text, ocr_conf


def extract_image(
    file_bytes: bytes,
    *,
    filename: str = "image.png",
    max_pixels: int = 25_000_000,
    ocr_timeout_seconds: float = 20.0,
    ocr_languages: str = "eng",
) -> ExtractedDocument:
    """Extract text from an image via bounded OCR without mutating global Pillow state."""
    content_hash = sha256_bytes(file_bytes)
    warnings: list[ExtractionWarning] = []
    blocks: list[ExtractedBlock] = []

    try:
        # Image.open reads headers lazily; check dimensions locally before decoding pixels.
        opened: Image.Image = Image.open(io.BytesIO(file_bytes))
        width, height = opened.size
        if width * height > max_pixels:
            opened.close()
            raise PayloadTooLargeError(
                f"Image dimensions {width}x{height} exceed pixel limit {max_pixels}."
            )
        img_format = (opened.format or "PNG").upper()
        frame_count = int(getattr(opened, "n_frames", 1))
        if frame_count > 1:
            warnings.append(
                ExtractionWarning(
                    code="MULTI_FRAME_IMAGE",
                    message=(f"Image has {frame_count} frames; only the first frame was analyzed."),
                    page_number=1,
                )
            )
            opened.seek(0)
        img: Image.Image = ImageOps.exif_transpose(opened)
    except Image.DecompressionBombError as exc:
        raise PayloadTooLargeError(f"Image rejected as decompression bomb: {exc}") from exc
    except PayloadTooLargeError:
        raise
    except Exception as exc:
        raise ExtractionFailureError(f"Invalid or corrupt image file: {exc}") from exc

    ocr_text = ""
    ocr_confidence: float | None = None
    ocr_engine: str | None = None

    if HAS_PYTESSERACT and pytesseract is not None:
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(_ocr_image_data, img, ocr_languages)
        try:
            ocr_text, ocr_confidence = future.result(timeout=max(0.1, ocr_timeout_seconds))
            ocr_engine = "tesseract"
        except FuturesTimeoutError:
            warnings.append(
                ExtractionWarning(
                    code="OCR_TIMEOUT",
                    message=f"Tesseract OCR timed out after {ocr_timeout_seconds:.1f}s.",
                    page_number=1,
                )
            )
        except Exception as exc:
            warnings.append(
                ExtractionWarning(
                    code="OCR_FAILED",
                    message=f"Tesseract OCR failed: {exc}",
                    page_number=1,
                )
            )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    else:
        warnings.append(
            ExtractionWarning(
                code="OCR_UNAVAILABLE",
                message="Tesseract OCR binary or pytesseract is not available on this host.",
                page_number=1,
            )
        )

    char_cursor = 0
    if ocr_text:
        blocks.append(
            ExtractedBlock(
                element_type="paragraph",
                text=ocr_text,
                page_number=1,
                reading_order=1,
                figure_id="fig_1",
                char_start=0,
                char_end=len(ocr_text),
                extraction_method="ocr",
                ocr_confidence=ocr_confidence,
            )
        )
        char_cursor = len(ocr_text) + 1
        if ocr_confidence is not None and ocr_confidence < 0.65:
            warnings.append(
                ExtractionWarning(
                    code="LOW_OCR_CONFIDENCE",
                    message=f"Image OCR confidence is low ({ocr_confidence:.2f}).",
                    page_number=1,
                )
            )

    if len(ocr_text) < 20:
        warnings.append(
            ExtractionWarning(
                code="VISUAL_CONTENT_NOT_ANALYZED",
                message=(
                    "Little or no readable text detected via OCR. Image ingestion is OCR-only; "
                    "charts, diagrams, and photos cannot be visually interpreted."
                ),
                page_number=1,
            )
        )

    status = (
        ExtractionStatus.PARTIAL
        if not blocks
        else (ExtractionStatus.SUCCEEDED_WITH_WARNINGS if warnings else ExtractionStatus.SUCCEEDED)
    )
    return ExtractedDocument(
        source_type=SourceType.IMAGE,
        logical_source_key=f"image:{uuid.uuid4().hex}",
        original_filename=filename,
        title=filename,
        content_hash=content_hash,
        raw_char_count=char_cursor,
        page_count=1,
        parser_name=PARSER_NAME,
        parser_version=PARSER_VERSION,
        status=status,
        blocks=blocks,
        warnings=warnings,
        metadata={
            "width": width,
            "height": height,
            "format": img_format,
            "frame_count": frame_count,
            "ocr_engine": ocr_engine,
            "ocr_languages": ocr_languages if ocr_engine else None,
            "ocr_confidence": ocr_confidence,
        },
    )
