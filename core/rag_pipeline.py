"""End-to-end RAG pipeline: PDF ingestion, BM25 retrieval, Ollama generation, and citation verification."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Union

from core.chunker import chunk_pages
from core.config import DOCUMENTS_DIR, RAGConfig, REFUSAL_MESSAGE
from core.database import Database, DocumentRecord
from core.llm import OllamaClient
from core.pdf_processor import PDFExtractionError, ScannedPDFError, extract_pdf_pages
from core.retriever import BM25Retriever, RetrievedChunk, tokenize


_CITATION_NUM_RE = re.compile(r"\[(\d+)\]")
_REFUSAL_PHRASES = (
    "insufficient_evidence",
    "couldn't find",
    "could not find",
    "not mentioned in the provided",
    "not specified in the provided",
    "no information in the provided",
    "does not contain information",
    "cannot answer based on the provided",
)


@dataclass
class Citation:
    """Verified citation pointing to a specific document page and passage."""

    index: int
    doc_id: int
    doc_name: str
    page_number: int
    chunk_index: int
    passage_text: str
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RAGResponse:
    """Structured answer returned by UniPulse AI's RAG engine."""

    question: str
    answer: str
    citations: List[Citation] = field(default_factory=list)
    retrieved: List[RetrievedChunk] = field(default_factory=list)
    grounded: bool = False
    refusal: bool = False
    latency_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    top_bm25_score: float = 0.0
    verification_notes: str = ""
    mode: str = "ollama"


def synthesize_extractive_answer(
    question: str,
    retrieved: Sequence[RetrievedChunk],
    max_sentences: int = 3,
) -> str:
    """Build a concise, strictly grounded answer directly from top retrieved sentences.

    Used as a transparent fallback when local Ollama is unavailable (e.g. hosted Cloud Run).
    """
    q_tokens = set(tokenize(question, remove_stopwords=True))
    scored_sentences: List[tuple[float, int, str]] = []

    for idx, item in enumerate(retrieved[:3], start=1):
        raw_text = item.chunk.text.strip()
        # Split on sentence boundaries while keeping clause labels intact
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw_text) if len(s.strip()) > 20]
        if not sentences:
            sentences = [raw_text]
        for sent in sentences:
            s_tokens = set(tokenize(sent, remove_stopwords=True))
            overlap = len(q_tokens.intersection(s_tokens))
            if overlap == 0 and idx > 1:
                continue
            score = overlap * 2.0 + (item.score * 0.1) - (idx * 0.15)
            scored_sentences.append((score, idx, sent))

    if not scored_sentences:
        top = retrieved[0].chunk.text.strip()
        excerpt = top[:360].rsplit(" ", 1)[0] + ("…" if len(top) > 360 else "")
        return f"From the indexed policy document: {excerpt} [1]"

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    chosen: List[str] = []
    seen_texts = set()
    for _, idx, sent in scored_sentences:
        norm = sent.lower()
        if norm in seen_texts:
            continue
        seen_texts.add(norm)
        chosen.append(f"{sent} [{idx}]")
        if len(chosen) >= max_sentences:
            break
    return " ".join(chosen)


def ingest_pdf(
    db: Database,
    source: Union[Path, bytes],
    filename: Optional[str] = None,
    is_sample: bool = False,
    config: Optional[RAGConfig] = None,
    allow_duplicate: bool = False,
) -> DocumentRecord:
    """Extract, validate, chunk, and index a PDF document into SQLite.

    Scanned/image-only PDFs are recorded with status='failed' and a clear warning
    instead of silently creating an empty index.
    """
    cfg = config or RAGConfig()
    resolved_name = filename or (source.name if isinstance(source, Path) else "uploaded.pdf")

    if isinstance(source, Path):
        raw_bytes = source.read_bytes()
    else:
        raw_bytes = source

    from core.pdf_processor import compute_sha256

    file_hash = compute_sha256(raw_bytes)
    if not allow_duplicate:
        existing = db.get_document_by_hash(file_hash)
        if existing and existing.status == "indexed":
            return existing

    doc_id = db.create_document(
        filename=resolved_name,
        file_hash=file_hash,
        status="processing",
        is_sample=is_sample,
    )

    try:
        extracted = extract_pdf_pages(raw_bytes, filename=resolved_name)
    except ScannedPDFError as exc:
        # Count pages if possible for better UI feedback
        page_count = 0
        try:
            import pymupdf

            with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf:
                page_count = pdf.page_count
        except Exception:
            pass
        db.mark_document_failed(doc_id, str(exc), page_count=page_count)
        return _require_doc(db, doc_id)
    except PDFExtractionError as exc:
        db.mark_document_failed(doc_id, str(exc), page_count=0)
        return _require_doc(db, doc_id)

    chunks = chunk_pages(
        doc_id=doc_id,
        doc_name=extracted.filename,
        pages=extracted.pages,
        chunk_size_words=cfg.chunk_size_words,
        chunk_overlap_words=cfg.chunk_overlap_words,
    )
    if not chunks:
        db.mark_document_failed(
            doc_id,
            f"'{resolved_name}' produced no indexable text chunks.",
            page_count=extracted.page_count,
        )
        return _require_doc(db, doc_id)

    page_rows = [{"page_number": p.page_number, "text": p.text} for p in extracted.pages]
    db.mark_document_indexed(
        doc_id=doc_id,
        pages=page_rows,
        chunks=chunks,
        warning_message=extracted.warning,
    )
    return _require_doc(db, doc_id)


def _require_doc(db: Database, doc_id: int) -> DocumentRecord:
    for doc in db.list_documents():
        if doc.id == doc_id:
            return doc
    raise RuntimeError(f"Document {doc_id} not found after ingestion.")


def seed_sample_documents(
    db: Database,
    docs_dir: Optional[Path] = None,
    config: Optional[RAGConfig] = None,
) -> List[DocumentRecord]:
    """Index bundled sample PDFs from data/documents/ if not already indexed."""
    folder = docs_dir or DOCUMENTS_DIR
    if not folder.exists():
        return []

    existing_docs = db.list_documents()
    if existing_docs:
        return []

    seeded: List[DocumentRecord] = []
    for pdf_path in sorted(folder.glob("*.pdf")):
        record = ingest_pdf(
            db=db,
            source=pdf_path,
            filename=pdf_path.name,
            is_sample=True,
            config=config,
        )
        seeded.append(record)
    return seeded


def _format_context_passages(retrieved: Sequence[RetrievedChunk], max_chars: int) -> str:
    blocks: List[str] = []
    used = 0
    for idx, item in enumerate(retrieved, start=1):
        block = (
            f"[{idx}] Source: {item.chunk.doc_name} (Page {item.chunk.page_number})\n"
            f"{item.chunk.text.strip()}"
        )
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block) + 2
    return "\n\n".join(blocks)


def _build_messages(
    question: str,
    context_block: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    system_prompt = (
        "You are UniPulse AI, a grounded university policy assistant.\n"
        "Answer the user's question ONLY using the numbered source passages provided.\n"
        "Rules:\n"
        "1. Every factual claim must be directly supported by a passage and cited inline like [1] or [2].\n"
        "2. Do NOT guess, extrapolate, or use outside knowledge.\n"
        "3. If the passages do not contain enough evidence to answer the question clearly, "
        "reply with exactly: INSUFFICIENT_EVIDENCE\n"
        "4. Keep answers concise, clear, and accurate for a university administrator."
    )
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if chat_history:
        for msg in chat_history[-4:]:
            if msg.get("role") in ("user", "assistant") and msg.get("content"):
                messages.append({"role": msg["role"], "content": msg["content"]})

    user_prompt = (
        f"Source passages:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Provide a concise answer with inline citations [1], [2], etc., or reply INSUFFICIENT_EVIDENCE."
    )
    messages.append({"role": "user", "content": user_prompt})
    return messages


def verify_and_build_citations(
    raw_answer: str,
    retrieved: Sequence[RetrievedChunk],
) -> tuple[str, List[Citation], bool, bool, str]:
    """Verify that LLM citations map to real retrieved passages and detect refusals/unsupported claims.

    Returns:
        (cleaned_answer, verified_citations, grounded, is_refusal, verification_notes)
    """
    lower = raw_answer.strip().lower()
    if not raw_answer.strip() or any(phrase in lower for phrase in _REFUSAL_PHRASES):
        return (
            REFUSAL_MESSAGE,
            [],
            False,
            True,
            "Model indicated insufficient evidence in retrieved passages.",
        )

    referenced_nums = [int(m) for m in _CITATION_NUM_RE.findall(raw_answer)]
    valid_indices: List[int] = []
    invalid_indices: List[int] = []
    for num in referenced_nums:
        if 1 <= num <= len(retrieved):
            if num not in valid_indices:
                valid_indices.append(num)
        else:
            invalid_indices.append(num)

    cleaned_answer = raw_answer.strip()
    if invalid_indices:
        for bad in set(invalid_indices):
            cleaned_answer = re.sub(rf"\s*\[{bad}\]", "", cleaned_answer)

    if not valid_indices:
        # Check if answer shares meaningful factual overlap with top retrieved chunks;
        # if it neither cites a source nor grounds in top passages, reject it safely.
        answer_tokens = set(tokenize(cleaned_answer, remove_stopwords=True))
        best_idx = 0
        best_overlap = 0
        for idx, item in enumerate(retrieved, start=1):
            chunk_tokens = set(tokenize(item.chunk.text, remove_stopwords=True))
            overlap = len(answer_tokens.intersection(chunk_tokens))
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = idx

        # Also verify any numbers in the answer appear in the retrieved context
        context_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", " ".join(r.chunk.text for r in retrieved)))
        answer_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", cleaned_answer))
        unseen_numbers = answer_numbers - context_numbers

        if best_overlap >= 3 and not unseen_numbers and best_idx > 0:
            valid_indices = [best_idx]
            cleaned_answer = f"{cleaned_answer} [{best_idx}]"
            note = "Auto-linked unformatted citation after lexical and numeric verification."
        else:
            return (
                REFUSAL_MESSAGE,
                [],
                False,
                True,
                "Rejected answer lacking valid supporting citations.",
            )
    else:
        note = "All cited passages verified against retrieved chunks."
        if invalid_indices:
            note += f" Removed invalid citation markers: {sorted(set(invalid_indices))}."

    # Verify numeric claims against cited passages + retrieved set
    cited_text = " ".join(retrieved[i - 1].chunk.text for i in valid_indices)
    cited_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", cited_text))
    all_retrieved_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", " ".join(r.chunk.text for r in retrieved)))
    # Strip citation bracket numbers before checking numeric grounding
    text_without_refs = _CITATION_NUM_RE.sub("", cleaned_answer)
    answer_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", text_without_refs))
    ungrounded_numbers = answer_numbers - all_retrieved_numbers
    if ungrounded_numbers and len(ungrounded_numbers) >= 2 and not cited_numbers:
        return (
            REFUSAL_MESSAGE,
            [],
            False,
            True,
            f"Rejected answer containing ungrounded numbers: {sorted(ungrounded_numbers)}.",
        )

    citations = [
        Citation(
            index=i,
            doc_id=retrieved[i - 1].chunk.doc_id,
            doc_name=retrieved[i - 1].chunk.doc_name,
            page_number=retrieved[i - 1].chunk.page_number,
            chunk_index=retrieved[i - 1].chunk.chunk_index,
            passage_text=retrieved[i - 1].chunk.text,
            score=round(retrieved[i - 1].score, 3),
        )
        for i in valid_indices
    ]
    return cleaned_answer, citations, True, False, note


def answer_question(
    question: str,
    db: Database,
    doc_ids: Optional[List[int]] = None,
    config: Optional[RAGConfig] = None,
    llm_client: Optional[OllamaClient] = None,
    cloud_client: Optional[Any] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    allow_cloud_fallback: bool = False,
    allow_extractive_fallback: bool = False,
) -> RAGResponse:
    """Execute the full RAG pipeline: retrieve -> gate -> generate -> verify citations."""
    cfg = config or RAGConfig()
    client = llm_client or OllamaClient(cfg)
    total_start = time.perf_counter()

    chunks = db.get_chunks(doc_ids=doc_ids)
    if not chunks:
        return RAGResponse(
            question=question,
            answer="No indexed documents are available. Upload a PDF in the Knowledge Base first.",
            grounded=False,
            refusal=True,
            latency_ms=(time.perf_counter() - total_start) * 1000.0,
            verification_notes="No indexed chunks found for selected documents.",
        )

    ret_start = time.perf_counter()
    retriever = BM25Retriever(chunks)
    retrieved = retriever.retrieve(question, top_k=cfg.top_k)
    retrieval_ms = (time.perf_counter() - ret_start) * 1000.0

    top_score = retrieved[0].score if retrieved else 0.0
    max_term_overlap = max((len(r.matched_terms) for r in retrieved), default=0)
    max_coverage = max((r.query_coverage for r in retrieved), default=0.0)

    if (
        not retrieved
        or top_score < cfg.min_bm25_score
        or max_term_overlap < cfg.min_query_term_overlap
        or max_coverage < cfg.min_query_coverage
    ):
        return RAGResponse(
            question=question,
            answer=REFUSAL_MESSAGE,
            citations=[],
            retrieved=retrieved,
            grounded=False,
            refusal=True,
            latency_ms=(time.perf_counter() - total_start) * 1000.0,
            retrieval_ms=retrieval_ms,
            top_bm25_score=top_score,
            verification_notes=(
                f"Blocked before generation (top_bm25={top_score:.2f}, "
                f"term_overlap={max_term_overlap}, coverage={max_coverage:.2f})."
            ),
        )

    from core.llm import CloudLLMError, OllamaError, OpenAICompatibleClient

    context_block = _format_context_passages(retrieved, max_chars=cfg.max_context_chars)
    messages = _build_messages(question=question, context_block=context_block, chat_history=chat_history)

    used_mode = "ollama"
    try:
        llm_resp = client.chat(messages=messages)
        raw_text = llm_resp.text
        gen_ms = llm_resp.latency_ms
    except OllamaError:
        c_client = cloud_client or OpenAICompatibleClient(cfg)
        if allow_cloud_fallback and c_client.is_configured():
            try:
                cloud_resp = c_client.chat(messages=messages)
                used_mode = "cloud"
                raw_text = cloud_resp.text
                gen_ms = cloud_resp.latency_ms
            except CloudLLMError:
                if not allow_extractive_fallback:
                    raise
                used_mode = "extractive"
                raw_text = synthesize_extractive_answer(question, retrieved)
                gen_ms = 0.0
        elif allow_extractive_fallback:
            used_mode = "extractive"
            raw_text = synthesize_extractive_answer(question, retrieved)
            gen_ms = 0.0
        else:
            raise

    cleaned_answer, citations, grounded, is_refusal, notes = verify_and_build_citations(
        raw_text, retrieved
    )
    if used_mode == "cloud" and grounded:
        notes = f"Cloud LLM fallback ({cfg.cloud_model_name}). {notes}"
    elif used_mode == "extractive" and grounded:
        notes = f"Verified passage extraction fallback (Ollama offline). {notes}"

    total_ms = (time.perf_counter() - total_start) * 1000.0
    return RAGResponse(
        question=question,
        answer=cleaned_answer,
        citations=citations,
        retrieved=retrieved,
        grounded=grounded,
        refusal=is_refusal,
        latency_ms=total_ms,
        retrieval_ms=retrieval_ms,
        generation_ms=gen_ms,
        top_bm25_score=top_score,
        verification_notes=notes,
        mode=used_mode,
    )
