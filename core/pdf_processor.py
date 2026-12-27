"""PDF text extraction using PyMuPDF with page-number preservation and scanned-PDF detection."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import List, Optional, Union

import pymupdf


class PDFExtractionError(RuntimeError):
    """Raised when a PDF cannot be opened or contains no pages."""


class ScannedPDFError(PDFExtractionError):
    """Raised when a PDF has no extractable text (e.g. scanned/image-only PDF)."""


@dataclass
class ExtractedPage:
    """Single extracted PDF page with 1-indexed page number."""

    page_number: int
    text: str


@dataclass
class ExtractedDocument:
    """Result of extracting text from a PDF document."""

    filename: str
    file_hash: str
    page_count: int
    pages: List[ExtractedPage]
    warning: Optional[str] = None


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 hash of raw PDF bytes."""
    return hashlib.sha256(data).hexdigest()


def _clean_page_text(raw_text: str) -> str:
    """Normalize whitespace while keeping paragraph and clause structure intact."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    cleaned_lines: List[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                cleaned_lines.append("")
        else:
            blank_run = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def extract_pdf_pages(
    source: Union[Path, bytes],
    filename: Optional[str] = None,
) -> ExtractedDocument:
    """Extract text page-by-page from a PDF path or raw bytes.

    Raises ScannedPDFError if the PDF appears image-only / has no extractable text,
    so the UI can display a clear warning instead of silently creating an empty index.
    """
    if isinstance(source, Path):
        raw_bytes = source.read_bytes()
        resolved_name = filename or source.name
    else:
        raw_bytes = source
        resolved_name = filename or "uploaded_document.pdf"

    file_hash = compute_sha256(raw_bytes)

    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFExtractionError(f"Could not open '{resolved_name}' as a valid PDF: {exc}") from exc

    try:
        page_count = doc.page_count
        if page_count == 0:
            raise PDFExtractionError(f"'{resolved_name}' contains 0 pages.")

        pages: List[ExtractedPage] = []
        total_chars = 0
        non_empty_pages = 0

        for idx in range(page_count):
            page = doc.load_page(idx)
            cleaned = _clean_page_text(page.get_text("text") or "")
            if cleaned:
                non_empty_pages += 1
                total_chars += len(cleaned)
            pages.append(ExtractedPage(page_number=idx + 1, text=cleaned))

        avg_chars = total_chars / max(page_count, 1)
        if non_empty_pages == 0 or total_chars < 40 or (avg_chars < 15 and total_chars < 120):
            raise ScannedPDFError(
                f"'{resolved_name}' appears to be a scanned or image-only PDF "
                f"({page_count} page(s), {total_chars} extractable characters). "
                "Please run OCR on this file before uploading."
            )

        warning: Optional[str] = None
        empty_pages = page_count - non_empty_pages
        if empty_pages > 0:
            warning = (
                f"{empty_pages} of {page_count} page(s) contained no extractable text "
                "(possibly scanned images or blank dividers)."
            )

        return ExtractedDocument(
            filename=resolved_name,
            file_hash=file_hash,
            page_count=page_count,
            pages=pages,
            warning=warning,
        )
    finally:
        doc.close()
