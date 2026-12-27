"""Pytest suite for PDF ingestion, scanned-PDF rejection, and BM25 retrieval."""

from pathlib import Path
import tempfile

import pymupdf
import pytest

from core.chunker import chunk_pages
from core.database import Database
from core.pdf_processor import ScannedPDFError, extract_pdf_pages
from core.rag_pipeline import ingest_pdf
from core.retriever import BM25Retriever


def _make_text_pdf(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    return doc.tobytes()


def _make_blank_pdf(num_pages: int = 2) -> bytes:
    doc = pymupdf.open()
    for _ in range(num_pages):
        doc.new_page()
    return doc.tobytes()


def test_pdf_extraction_preserves_page_numbers():
    pdf_bytes = _make_text_pdf([
        "Section 1.1 Course registration opens on Monday for all B.Tech students.",
        "Section 6.1 Minimum attendance required for exam eligibility is 75 percent.",
    ])
    extracted = extract_pdf_pages(pdf_bytes, filename="test_regs.pdf")
    assert extracted.page_count == 2
    assert extracted.pages[0].page_number == 1
    assert extracted.pages[1].page_number == 2
    assert "75 percent" in extracted.pages[1].text


def test_scanned_pdf_raises_clear_error_and_marks_failed():
    blank_bytes = _make_blank_pdf(num_pages=3)
    with pytest.raises(ScannedPDFError):
        extract_pdf_pages(blank_bytes, filename="scanned_circular.pdf")

    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(Path(tmpdir) / "test.db")
        record = ingest_pdf(db, source=blank_bytes, filename="scanned_circular.pdf")
        assert record.status == "failed"
        assert record.chunk_count == 0
        assert "scanned or image-only" in (record.error_message or "").lower()


def test_bm25_retrieves_exact_attendance_page():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(Path(tmpdir) / "test.db")
        pages = [f"Filler policy paragraph {i} regarding hostel laundry schedule." for i in range(1, 10)]
        pages[5] = (
            "Clause 6.1.1 Minimum attendance required for End-Semester Examination eligibility "
            "is 75% in each theory and laboratory course. Medical condonation up to 10% may be approved."
        )
        pdf_bytes = _make_text_pdf(pages)
        record = ingest_pdf(db, source=pdf_bytes, filename="Academic Regulations.pdf")
        assert record.status == "indexed"

        chunks = db.get_chunks([record.id])
        retriever = BM25Retriever(chunks)
        hits = retriever.retrieve("What is the minimum attendance required for exam eligibility?", top_k=3)
        assert hits
        assert hits[0].chunk.page_number == 6
        assert "75%" in hits[0].chunk.text
