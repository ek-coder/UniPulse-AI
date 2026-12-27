"""Page-preserving text chunker for academic policy and regulation PDFs."""

from typing import Any, Dict, List

from core.pdf_processor import ExtractedPage


def chunk_pages(
    doc_id: int,
    doc_name: str,
    pages: List[ExtractedPage],
    chunk_size_words: int = 180,
    chunk_overlap_words: int = 40,
) -> List[Dict[str, Any]]:
    """Split extracted PDF pages into overlapping word windows while preserving page numbers.

    Chunking operates within page boundaries so every chunk maps unambiguously to a
    single document page number for exact citations.
    """
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    if chunk_overlap_words < 0 or chunk_overlap_words >= chunk_size_words:
        raise ValueError("chunk_overlap_words must be >= 0 and < chunk_size_words")

    chunks: List[Dict[str, Any]] = []
    step = chunk_size_words - chunk_overlap_words

    for page in pages:
        text = page.text.strip()
        if not text:
            continue

        words = text.split()
        if len(words) <= chunk_size_words:
            chunks.append(
                {
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "page_number": page.page_number,
                    "chunk_index": 0,
                    "text": text,
                }
            )
            continue

        chunk_idx = 0
        for start in range(0, len(words), step):
            window = words[start : start + chunk_size_words]
            if not window:
                break
            chunks.append(
                {
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "page_number": page.page_number,
                    "chunk_index": chunk_idx,
                    "text": " ".join(window),
                }
            )
            chunk_idx += 1
            if start + chunk_size_words >= len(words):
                break

    return chunks
