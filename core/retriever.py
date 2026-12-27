"""BM25 lexical retriever tailored for university regulations, clauses, and handbooks."""

from dataclasses import dataclass
import re
from typing import List, Optional, Set

from rank_bm25 import BM25Okapi

from core.database import ChunkRecord


STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "i", "if", "in", "into", "is", "it", "its", "may", "might", "must", "no",
    "not", "of", "on", "or", "our", "shall", "should", "such", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "under",
    "was", "were", "what", "when", "where", "which", "who", "will", "with",
    "would", "you", "your",
}

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize text while preserving clause numbers (e.g. 4.2.1) and numeric thresholds."""
    raw_tokens = _TOKEN_PATTERN.findall(text.lower())
    tokens: List[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        tokens.append(tok)
    return tokens


@dataclass
class RetrievedChunk:
    """A retrieved document chunk paired with its BM25 score and query term overlap."""

    chunk: ChunkRecord
    score: float
    matched_terms: List[str]
    query_coverage: float = 0.0


class BM25Retriever:
    """In-memory BM25 index built from SQLite chunks."""

    def __init__(self, chunks: List[ChunkRecord]) -> None:
        self.chunks = chunks
        self._tokenized_corpus = [tokenize(c.text, remove_stopwords=True) for c in chunks]
        # Keep non-empty fallback tokens for edge cases
        self._tokenized_corpus = [
            toks if toks else tokenize(c.text, remove_stopwords=False)
            for toks, c in zip(self._tokenized_corpus, chunks)
        ]
        self._bm25: Optional[BM25Okapi] = (
            BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
        )

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        """Rank chunks against the query using BM25."""
        if not self._bm25 or not self.chunks:
            return []

        query_tokens = tokenize(query, remove_stopwords=True)
        if not query_tokens:
            query_tokens = tokenize(query, remove_stopwords=False)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        query_token_set = set(query_tokens)

        scored_items: List[tuple[int, float, List[str], float]] = []
        for idx in range(len(self.chunks)):
            raw_score = float(scores[idx])
            chunk_tokens = set(self._tokenized_corpus[idx])
            matched = sorted(query_token_set.intersection(chunk_tokens))
            coverage = len(matched) / max(len(query_token_set), 1)
            effective_score = raw_score
            if effective_score <= 0.0 and len(self.chunks) <= 3 and matched:
                effective_score = len(matched) * 1.5
            if effective_score > 0.0:
                scored_items.append((idx, effective_score, matched, coverage))

        scored_items.sort(key=lambda x: x[1], reverse=True)
        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                score=score,
                matched_terms=matched,
                query_coverage=coverage,
            )
            for idx, score, matched, coverage in scored_items[:top_k]
        ]
