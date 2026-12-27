# UniPulse AI — RAG Failure Analysis

This note documents the three primary failure patterns identified during evaluation across the 25 benchmark questions (`evaluation/questions.csv`) and the architectural fixes implemented in `core/`.

---

## Failure 1: False Retrieval Matches on Unanswerable Queries (Hallucination Risk)

- **Symptom (Before):** Questions completely outside the university policy corpus matched incidental vocabulary—for example, *Q21 (tuition fee refund schedule for international PhD exchange scholars in Germany)* scored `8.50` BM25 (`2/9` query terms: `"exchange"`, `"international"`) and *Q24 (guaranteed placement salary package)* scored `3.65` (`1/7` terms: `"cell"`). Under the uncalibrated baseline gate (`min_bm25_score=0.05`, `min_query_coverage=0.0`), **0.0% of unanswerable questions were refused** (`20.0%` false-answer rate).
- **Root Cause:** Raw BM25 scores scale with corpus length and reward isolated rare-term hits, so a fixed low score floor cannot separate true topical matches (`coverage 0.57–1.00`) from coincidental 1–2 word overlaps (`coverage 0.12–0.22`).
- **Fix Implemented:**
  - Added stopword filtering and clause-aware tokenization in `core/retriever.py` (`tokenize`) plus scale-invariant `query_coverage` calculation on `RetrievedChunk`.
  - Enforced `min_bm25_score = 1.25` and `min_query_coverage = 0.35` in `core/rag_pipeline.py` prior to calling `OllamaClient.chat()`.
- **Verification:** Unanswerable refusal rate improved from **0.0% to 100.0%** across Q21–Q25 while preserving **100.0% citation page hit rate** across Q01–Q20.

---

## Failure 2: Single-Passage (`top_k=1`) Misses Multi-Clause Rules on Policy Pages

- **Symptom (Before):** Questions spanning multiple clauses or closely worded policy sections (e.g., *Q02: medical condonation exception*, *Q03: On-Duty leave days*, *Q19: CIE/SEE evaluation split*) occasionally ranked a secondary mention first when `top_k=1` and chunk windows were large (`450` words, `0` overlap).
- **Root Cause:** Oversized chunks diluted exact clause-term density in BM25 length normalization, and `top_k=1` left zero margin when a related overview paragraph scored slightly higher than the specific clause page.
- **Fix Implemented:**
  - Tuned `RAGConfig` to smaller page-anchored chunks (`chunk_size_words=180`, `chunk_overlap_words=40`) and `top_k=5` in `core/config.py`.
  - Kept chunking strictly inside page boundaries (`core/chunker.py`) so every retrieved passage maps to an exact single `page_number`.
- **Verification:** Citation page hit rate and keyword recall improved cleanly across all 20 answerable questions while keeping total context under `5,500` chars (`num_ctx=2048`) for 4 GB VRAM compatibility.

---

## Failure 3: Unverified or Fabricated Citation Markers & Numbers

- **Symptom (Observed in Small-Model Testing):** Compact 3B local models can occasionally emit invalid citation brackets (e.g., `[7]` when only `[1]..[5]` were supplied), omit citation brackets entirely, or introduce plausible-sounding numbers not present in the source passage.
- **Root Cause:** Trusting raw LLM text directly without post-generation verification.
- **Fix Implemented:**
  - Built `verify_and_build_citations()` in `core/rag_pipeline.py`:
    1. Strips out-of-range citation indices and verifies every cited `[n]` corresponds to a real retrieved chunk in SQLite.
    2. Checks numeric grounding against retrieved passages when citations are missing or malformed.
    3. Normalizes any uncertain or unsupported response to the explicit `REFUSAL_MESSAGE`.
- **Verification:** Covered by `tests/test_citations.py::test_verify_rejects_fabricated_citation_index`.
