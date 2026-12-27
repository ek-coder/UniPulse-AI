"""Pytest suite for citation verification and honest refusal when evidence is missing."""

from pathlib import Path
import tempfile

import pymupdf

from core.config import RAGConfig, REFUSAL_MESSAGE
from core.database import ChunkRecord, Database
from core.llm import LLMResponse
from core.rag_pipeline import answer_question, ingest_pdf, verify_and_build_citations
from core.retriever import RetrievedChunk


class _FakeLLMClient:
    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text

    def chat(self, messages, **kwargs):
        return LLMResponse(text=self.reply_text, model="fake-qwen", latency_ms=12.0)


def test_verify_and_build_citations_valid_citation():
    retrieved = [
        RetrievedChunk(
            chunk=ChunkRecord(
                id=1,
                doc_id=10,
                doc_name="Academic Regulations.pdf",
                page_number=24,
                chunk_index=0,
                text="Minimum attendance is 75% in each course for End-Semester Examination eligibility.",
            ),
            score=4.5,
            matched_terms=["minimum", "attendance", "75"],
        )
    ]
    ans, citations, grounded, refusal, _ = verify_and_build_citations(
        "Students must maintain 75% attendance to sit for exams [1].",
        retrieved,
    )
    assert grounded is True
    assert refusal is False
    assert len(citations) == 1
    assert citations[0].doc_name == "Academic Regulations.pdf"
    assert citations[0].page_number == 24
    assert "[1]" in ans


def test_verify_rejects_fabricated_citation_index():
    retrieved = [
        RetrievedChunk(
            chunk=ChunkRecord(
                id=1,
                doc_id=10,
                doc_name="Student Handbook.pdf",
                page_number=5,
                chunk_index=0,
                text="Undergraduate students may borrow up to 5 library books for 14 days.",
            ),
            score=3.2,
            matched_terms=["library", "books"],
        )
    ]
    # Model cites [99] which doesn't exist and invents ungrounded numbers
    ans, citations, grounded, refusal, _ = verify_and_build_citations(
        "Students can borrow 99 books for 365 days [99].",
        retrieved,
    )
    assert grounded is False
    assert refusal is True
    assert citations == []
    assert ans == REFUSAL_MESSAGE


def test_out_of_scope_question_triggers_honest_refusal():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Section 6.1: Minimum attendance for exam eligibility is 75 percent.")
    pdf_bytes = doc.tobytes()

    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(Path(tmpdir) / "test.db")
        ingest_pdf(db, source=pdf_bytes, filename="regs.pdf")

        # Ask something totally unrelated to trigger retrieval gate before LLM call
        resp = answer_question(
            question="Which external vendor supplies solar panels for the campus microgrid?",
            db=db,
            config=RAGConfig(),
            llm_client=_FakeLLMClient("Should never be called"),
        )
        assert resp.refusal is True
        assert resp.grounded is False
        assert resp.citations == []
        assert "couldn't find" in resp.answer.lower()


def test_extractive_fallback_when_ollama_offline():
    from core.llm import OllamaError

    class _OfflineClient:
        def chat(self, messages, **kwargs):
            raise OllamaError("Connection refused")

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Clause 6.1.1: Every student must maintain at least 75% attendance in each registered course for exam eligibility.",
    )
    pdf_bytes = doc.tobytes()

    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(Path(tmpdir) / "test.db")
        ingest_pdf(db, source=pdf_bytes, filename="Academic Regulations.pdf")
        resp = answer_question(
            question="What is the minimum attendance required for exam eligibility?",
            db=db,
            config=RAGConfig(),
            llm_client=_OfflineClient(),
            allow_extractive_fallback=True,
        )
        assert resp.grounded is True
        assert resp.refusal is False
        assert resp.mode == "extractive"
        assert "75%" in resp.answer
        assert resp.citations and resp.citations[0].page_number == 1


def test_cloud_fallback_when_ollama_offline_and_verifies_citations():
    from core.llm import OllamaError

    class _OfflineOllama:
        def chat(self, messages, **kwargs):
            raise OllamaError("Connection refused")

    class _FakeCloudClient:
        def is_configured(self):
            return True

        def chat(self, messages, **kwargs):
            return LLMResponse(
                text="Students must maintain at least 75% attendance in each registered course [1].",
                model="llama-3.1-8b-instant",
                latency_ms=45.0,
            )

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Clause 6.1.1: Every student must maintain at least 75% attendance in each registered course for exam eligibility.",
    )
    pdf_bytes = doc.tobytes()

    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(Path(tmpdir) / "test.db")
        ingest_pdf(db, source=pdf_bytes, filename="Academic Regulations.pdf")
        resp = answer_question(
            question="What is the minimum attendance required for exam eligibility?",
            db=db,
            config=RAGConfig(),
            llm_client=_OfflineOllama(),
            cloud_client=_FakeCloudClient(),
            allow_cloud_fallback=True,
            allow_extractive_fallback=True,
        )
        assert resp.grounded is True
        assert resp.refusal is False
        assert resp.mode == "cloud"
        assert "75%" in resp.answer
        assert resp.citations and resp.citations[0].page_number == 1
