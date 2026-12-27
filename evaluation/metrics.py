"""Evaluation metrics for UniPulse AI RAG accuracy, citations, hallucinations, latency, and memory."""

from typing import List
import psutil


def keyword_recall(answer: str, expected_keywords_pipe: str) -> float:
    """Compute fraction of expected pipe-separated keywords/phrases present in the answer."""
    if not expected_keywords_pipe or not str(expected_keywords_pipe).strip():
        return 1.0
    keywords = [k.strip().lower() for k in str(expected_keywords_pipe).split("|") if k.strip()]
    if not keywords:
        return 1.0
    ans_lower = (answer or "").lower()
    hits = sum(1 for kw in keywords if kw in ans_lower)
    return hits / len(keywords)


def citation_matches_expected(
    citations: List[dict],
    expected_doc: str,
    expected_page: int,
) -> bool:
    """Return True if at least one verified citation matches the expected document and page."""
    if not citations:
        return False
    for cit in citations:
        if (
            str(cit.get("doc_name", "")).strip().lower() == str(expected_doc).strip().lower()
            and int(cit.get("page_number", -1)) == int(expected_page)
        ):
            return True
    return False


def get_process_memory_mb() -> float:
    """Return current process Resident Set Size (RSS) memory in MB."""
    proc = psutil.Process()
    return round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
