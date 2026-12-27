"""Central configuration for UniPulse AI."""

from dataclasses import dataclass
from pathlib import Path
import os
from typing import Optional


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
UPLOADS_DIR = DATA_DIR / "uploads"
ASSETS_DIR = BASE_DIR / "assets"
REPORTS_DIR = BASE_DIR / "reports"
EVALUATION_DIR = BASE_DIR / "evaluation"

DEFAULT_DB_PATH = Path(os.getenv("UNIPULSE_DB_PATH", str(DATA_DIR / "unipulse.db")))
DEFAULT_STUDENTS_CSV = DATA_DIR / "sample_students.csv"
CUSTOM_STUDENTS_CSV = DATA_DIR / "custom_students.csv"
DEFAULT_UNIVERSITIES_CSV = DATA_DIR / "universities.csv"


def _get_setting(key: str, default: str = "") -> str:
    """Read setting from environment variables first, falling back to Streamlit secrets."""
    val = os.getenv(key)
    if val is not None and str(val).strip():
        return str(val).strip()
    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = st.secrets.get(key, "")
            if secret_val is not None and str(secret_val).strip():
                return str(secret_val).strip()
    except Exception:
        pass
    return default


@dataclass(frozen=True)
class RAGConfig:
    """Configuration parameters for document chunking, retrieval, and generation."""

    ollama_base_url: str = os.getenv("UNIPULSE_OLLAMA_URL", "http://localhost:11434")
    model_name: str = os.getenv("UNIPULSE_MODEL", "qwen2.5:3b")
    num_ctx: int = int(os.getenv("UNIPULSE_NUM_CTX", "2048"))
    temperature: float = 0.1
    max_tokens: int = int(os.getenv("UNIPULSE_MAX_TOKENS", "320"))
    request_timeout_sec: int = int(os.getenv("UNIPULSE_TIMEOUT_SEC", "120"))

    # Optional free OpenAI-compatible cloud fallback (e.g. Groq / OpenRouter) when Ollama is offline
    cloud_api_base_url: str = os.getenv("UNIPULSE_CLOUD_API_URL", "https://api.groq.com/openai/v1")
    cloud_model_name: str = os.getenv("UNIPULSE_CLOUD_MODEL", "llama-3.1-8b-instant")
    cloud_api_key: str = os.getenv("UNIPULSE_CLOUD_API_KEY", "")

    # Chunking parameters (words-based for consistent token budget on 3B model)
    chunk_size_words: int = 180
    chunk_overlap_words: int = 40

    # Retrieval & citation verification parameters
    top_k: int = 5
    min_bm25_score: float = 1.25
    min_query_term_overlap: int = 1
    min_query_coverage: float = 0.35
    max_context_chars: int = 5500


def resolve_runtime_config(custom_ollama_url: Optional[str] = None) -> RAGConfig:
    """Build RAGConfig from environment variables, Streamlit secrets, and optional session override."""
    ollama_url = (custom_ollama_url or "").strip() or _get_setting(
        "UNIPULSE_OLLAMA_URL", "http://localhost:11434"
    )
    return RAGConfig(
        ollama_base_url=ollama_url,
        model_name=_get_setting("UNIPULSE_MODEL", "qwen2.5:3b"),
        cloud_api_base_url=_get_setting(
            "UNIPULSE_CLOUD_API_URL", "https://api.groq.com/openai/v1"
        ),
        cloud_model_name=_get_setting("UNIPULSE_CLOUD_MODEL", "llama-3.1-8b-instant"),
        cloud_api_key=_get_setting("UNIPULSE_CLOUD_API_KEY", ""),
    )


DEFAULT_BASELINE_ATTENDANCE = 75.0
REFUSAL_MESSAGE = (
    "I couldn't find adequate supporting evidence for that in the selected university documents."
)
