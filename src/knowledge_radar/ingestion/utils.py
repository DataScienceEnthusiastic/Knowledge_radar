"""Shared ingestion utilities: hashing, normalization, magic-byte validation, and OCR detection."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import BinaryIO

from knowledge_radar.domain.enums import SourceType
from knowledge_radar.errors import PayloadTooLargeError, UnsupportedMediaError

try:
    import pytesseract

    HAS_PYTESSERACT = True
except ImportError:
    pytesseract = None
    HAS_PYTESSERACT = False


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_text(text: str) -> str:
    if not text:
        return ""
    cleaned = text.replace("\u00a0", " ").replace("\u200b", "").replace("\r\n", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    return "\n".join(lines).strip()


def read_bounded_stream(stream: BinaryIO, max_bytes: int) -> bytes:
    """Read a binary stream in chunks without loading unbounded payloads into RAM."""
    chunks: list[bytes] = []
    total = 0
    while True:
        part = stream.read(65536)
        if not part:
            break
        total += len(part)
        if total > max_bytes:
            raise PayloadTooLargeError(f"Upload exceeds maximum allowed size of {max_bytes} bytes.")
        chunks.append(part)
    return b"".join(chunks)


def detect_source_type_from_bytes(header: bytes, filename: str | None = None) -> SourceType:
    if header.startswith(b"%PDF-"):
        return SourceType.PDF
    if header.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"II*\x00", b"MM\x00*")):
        return SourceType.IMAGE
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return SourceType.IMAGE
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in (".txt", ".md"):
            # Reject obvious binary payloads masquerading as text.
            if b"\x00" in header:
                raise UnsupportedMediaError("Binary content is not allowed for text uploads.")
            return SourceType.TEXT
    raise UnsupportedMediaError(
        "Unsupported file format. Accepted types: PDF, PNG, JPEG, WebP, TIFF, TXT, MD."
    )


def autodetect_tesseract() -> bool:
    if not HAS_PYTESSERACT or pytesseract is None:
        return False
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and os.path.isfile(env_cmd):
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return True
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
        os.path.expanduser(r"~\AppData\Local\Tesseract-OCR\tesseract.exe"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            pytesseract.pytesseract.tesseract_cmd = candidate
            return True
    return False


autodetect_tesseract()
