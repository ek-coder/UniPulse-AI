"""Central configuration for UniPulse AI."""

from dataclasses import dataclass
from pathlib import Path
import os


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


@dataclass(frozen=True)
class RAGConfig:
    """Configuration parameters for document chunking, retrieval, and generation."""

    ollama_base_url: str = os.getenv("UNIPULSE_OLLAMA_URL", "http://localhost:11434")
    model_name: str = os.getenv("UNIPULSE_MODEL", "qwen2.5:3b")
    num_ctx: int = int(os.getenv("UNIPULSE_NUM_CTX", "2048"))
    temperature: float = 0.1
    max_tokens: int = int(os.getenv("UNIPULSE_MAX_TOKENS", "320"))
    request_timeout_sec: int = int(os.getenv("UNIPULSE_TIMEOUT_SEC", "120"))

    # Chunking parameters (words-based for consistent token budget on 3B model)
    chunk_size_words: int = 180
    chunk_overlap_words: int = 40

    # Retrieval & citation verification parameters
    top_k: int = 5
    min_bm25_score: float = 1.25
    min_query_term_overlap: int = 1
    min_query_coverage: float = 0.35
    max_context_chars: int = 5500


DEFAULT_BASELINE_ATTENDANCE = 75.0
REFUSAL_MESSAGE = (
    "I couldn't find adequate supporting evidence for that in the selected university documents."
)
