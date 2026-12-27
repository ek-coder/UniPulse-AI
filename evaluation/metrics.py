"""Evaluation metrics for UniPulse AI RAG accuracy, citations, hallucinations, latency, RAM, and GPU VRAM."""

import subprocess
from typing import List, Optional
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
    page_tolerance: int = 0,
) -> bool:
    """Return True if at least one verified citation matches the expected document and page."""
    if not citations:
        return False
    for cit in citations:
        if str(cit.get("doc_name", "")).strip().lower() == str(expected_doc).strip().lower():
            if abs(int(cit.get("page_number", -999)) - int(expected_page)) <= page_tolerance:
                return True
    return False


def get_process_memory_mb() -> float:
    """Return current process Resident Set Size (RSS) memory in MB."""
    proc = psutil.Process()
    return round(proc.memory_info().rss / (1024.0 * 1024.0), 2)


def get_system_ollama_memory_mb() -> float:
    """Return total RSS memory (MB) across Python process + local Ollama processes if running."""
    total_bytes = psutil.Process().memory_info().rss
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "ollama" in name and proc.info.get("memory_info"):
                total_bytes += proc.info["memory_info"].rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return round(total_bytes / (1024.0 * 1024.0), 2)


def get_gpu_vram_mb() -> Optional[float]:
    """Return GPU VRAM used in MB via nvidia-smi when an NVIDIA GPU is available, else None."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return None
        vals = [float(line.strip()) for line in out.splitlines() if line.strip()]
        return round(max(vals), 1) if vals else None
    except Exception:
        return None
