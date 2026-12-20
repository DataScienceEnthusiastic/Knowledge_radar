"""Standalone image ingestion with pixel-bomb limits, OCR confidence, and optional vision."""

from __future__ import annotations

import io
from typing import Protocol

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
PARSER_VERSION = "3.0.0"


class VisionProvider(Protocol):
    name: str

    def describe_image(self, image_bytes: bytes, mime_type: str) -> str: ...


def extract_image(
    file_bytes: bytes,
    *,
    filename: str = "image.png",
    max_pixels: int = 25_000_000,
    ocr_languages: str = "eng",
    vision_provider: VisionProvider | None = None,
) -> ExtractedDocument:
    """Extract text from an image via OCR and optionally an explicitly configured vision model."""
    Image.MAX_IMAGE_PIXELS = max_pixels
    content_hash = sha256_bytes(file_bytes)
    warnings: list[ExtractionWarning] = []
    blocks: list[ExtractedBlock] = []

    try:
        img = Image.open(io.BytesIO(file_bytes))
        width, height = img.size
        if width * height > max_pixels:
            raise PayloadTooLargeError(
                f"Image dimensions {width}x{height} exceed pixel limit {max_pixels}."
            )
        img_format = (img.format or "PNG").upper()
        img = ImageOps.exif_transpose(img)
    except Image.DecompressionBombError as exc:
        raise PayloadTooLargeError(f"Image rejected as decompression bomb: {exc}") from exc
    except PayloadTooLargeError:
        raise
    except Exception as exc:
        raise ExtractionFailureError(f"Invalid or corrupt image file: {exc}") from exc

    mime_type = f"image/{img_format.lower()}"
    ocr_text = ""
    ocr_confidence: float | None = None

    if HAS_PYTESSERACT and pytesseract is not None:
        try:
            data = pytesseract.image_to_data(
                img, lang=ocr_languages, output_type=pytesseract.Output.DICT
            )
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
            ocr_text = normalize_text(
                "\n".join(" ".join(words) for _k, words in sorted(lines.items()))
            )
            if confidences:
                ocr_confidence = round(sum(confidences) / len(confidences), 4)
        except Exception as exc:
            warnings.append(
                ExtractionWarning(
                    code="OCR_FAILED",
                    message=f"Tesseract OCR failed: {exc}",
                    page_number=1,
                )
            )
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

    if vision_provider is not None:
        try:
            description = normalize_text(vision_provider.describe_image(file_bytes, mime_type))
            if description:
                blocks.append(
                    ExtractedBlock(
                        element_type="figure",
                        text=description,
                        page_number=1,
                        reading_order=len(blocks) + 1,
                        figure_id="fig_1",
                        char_start=char_cursor,
                        char_end=char_cursor + len(description),
                        extraction_method=f"vision:{vision_provider.name}",
                    )
                )
                char_cursor += len(description) + 1
        except Exception as exc:
            warnings.append(
                ExtractionWarning(
                    code="VISION_FAILED",
                    message=f"Configured vision provider failed: {exc}",
                    page_number=1,
                )
            )
    elif len(ocr_text) < 20:
        warnings.append(
            ExtractionWarning(
                code="VISUAL_CONTENT_NOT_ANALYZED",
                message=(
                    "Little or no readable text detected via OCR. No vision model is configured, "
                    "so charts/diagrams/photos cannot be visually interpreted."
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
        logical_source_key=f"image:{filename.strip().lower()}",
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
            "ocr_confidence": ocr_confidence,
            "vision_provider": vision_provider.name if vision_provider else None,
        },
    )
