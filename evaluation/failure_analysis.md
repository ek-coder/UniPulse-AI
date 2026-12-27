# UniPulse AI — Evaluation & Failure Analysis (`Qwen2.5-3B` Local Benchmark)

This analysis records the **actual measured results** from running `evaluation/benchmark.py --mode full` against **local Ollama (`qwen2.5:3b`)** across all **25 original evaluation questions** (**10 easy**, **10 hard**, **5 unanswerable**) grounded on:
- `Anna University Academic Regulations 2023.pdf` (51 pages, genuine public university regulations PDF)
- `Student Handbook.pdf` (12 pages)
- `Examination Policy.pdf` (10 pages)

## Controlled Single-Variable Experiment (`Before` vs `After`)

To satisfy single-variable isolation, **only `chunk_size_words` changed** (`450` words → `180` words). Overlap (`40` words), `top_k` (`5`), retrieval coverage gate (`min_query_coverage = 0.35`), model (`qwen2.5:3b`), and prompt remained identical.

| Metric | Before (`450w` chunks) | After (`180w` chunks) |
| --- | --- | --- |
| Evaluation Mode | `full` (`qwen2.5:3b` via Ollama) | `full` (`qwen2.5:3b` via Ollama) |
| Overall Accuracy (25 Qs) | **76.0%** (19/25) | **76.0%** (19/25) |
| Easy Accuracy (10 Qs) | **80.0%** (8/10) | **60.0%** (6/10) |
| Hard Accuracy (10 Qs) | **60.0%** (6/10) | **80.0%** (8/10) |
| Unanswerable Refusal (5 Qs) | **100.0%** (5/5) | **100.0%** (5/5) |
| Citation Page Hit (20 Answerable Qs) | **80.0%** (16/20) | **90.0%** (18/20) |
| Avg Keyword Recall (20 Answerable Qs) | **0.558** | **0.563** |
| Hallucination Rate (25 Qs) | **0.0%** | **0.0%** |
| Avg Response Time (total / 25) | **10.13 s** | **31.58 s** |
| Peak System RAM (Python + Ollama RSS) | **212.1 MB** | **212.6 MB** |
| Peak GPU VRAM | `N/A (CPU-only host)` | `N/A (CPU-only host)` |

> **Hardware note:** This benchmark ran on a CPU-only Linux VM (`N/A (CPU-only host)` for GPU VRAM). `Peak System RAM` records the measured `psutil` RSS of the Python benchmark process plus the resident `ollama serve` daemon at question completion; on an NVIDIA GTX 1650 Ti (4 GB VRAM) Windows laptop, `qwen2.5:3b` (`Q4_K_M`, ~1.9 GB weights) stays within VRAM with substantially lower latency per answer.

---

## Three Worst Observed Failure Modes & Fixes

### 1. Degenerate Bare-Citation Output (`[1]` with Empty Body) — `Q07`, `Q10` (Both) and `Q02` (`180w`)
- **What failed:** On `Q07` (CGPA-to-percentage formula, `p.48`), `Q10` (CIE/SEE split, `Examination Policy.pdf p.4`), and `Q02` under `180w` (5-day medical certificate submission, `p.21`), BM25 retrieved the exact right page, but `qwen2.5:3b` emitted only the literal string `"[1]"` and stopped.
- **Root cause:** Under `temperature=0.1` and strict `[1]` citation formatting rules, the 3B model occasionally outputs the citation token before generating any explanation and terminates immediately. In `core/rag_pipeline.py`, `verify_and_build_citations()` checked `_CITATION_NUM_RE` and accepted `[1]` as valid (`grounded=True, refusal=False`) without checking whether non-citation prose existed (`0.0` keyword recall).
- **Fix & trade-off:** Add a minimum prose-length check in `verify_and_build_citations()` after stripping `[N]` markers (e.g., reject/retry once if stripped answer text is `< 12` characters, or fall back to an extractive sentence from the verified passage rather than returning an empty citation marker).

### 2. Oversized `450w` Chunks Causing Conservative Refusals on Hard Questions — `Q11`, `Q17`, `Q19` (`Before`)
- **What failed:** Under `450w` chunks, `qwen2.5:3b` refused (`INSUFFICIENT_EVIDENCE`, `cit_hit=False`) on three complex hard questions: `Q11` (65–75% medical attendance calculation + late certificate rule), `Q17` (Honours 8.5 CGPA, 18 extra credits, and opt-out equivalence), and `Q19` (HSC Break of Study + First Class with Distinction).
- **Root cause:** In dense multi-clause regulation PDFs, 450-word chunks span up to ~1.5 pages per hit. With `top_k=5` and `max_context_chars=4200` (`num_ctx=2048`), oversized chunks either truncate later retrieved passages or dilute the relevant sub-clause inside unrelated surrounding text, causing the conservative 3B prompt to refuse rather than synthesize.
- **Fix & trade-off:** Decreasing **only** `chunk_size_words` from `450` to `180` resolved `Q11` and `Q19` cleanly and lifted **Hard Accuracy from `60.0%` → `80.0%`** and **Citation Page Hit from `80.0%` → `90.0%`**, while keeping **Hallucination Rate at `0.0%`**. The trade-off is higher average latency (`31.58s` vs `10.13s` on CPU because `180w` passed more queries through full generation rather than fast refusals) and a drop on `Easy` (`80.0%` → `60.0%`) due to `Q02` (`[1]`) and `Q05` (clause boundary split).

### 3. Cross-Page & Boundary-Split Multi-Part Clauses — `Q13` (Both), `Q05` & `Q17` (`180w`)
- **What failed:** `Q13` (final-semester course withdrawal circumstances and supplementary exam timeline on `p.22`) refused in both configurations. Under `180w`, `Q05` (minimum/maximum HSC duration on `p.7`) also refused, and `Q17` answered the `8.5` CGPA and opt-out `OEC` equivalence on `p.45` (`kw=0.25`) while missing the `18 extra credits` requirement printed on `p.44`.
- **Root cause:** `core/chunker.py` chunks strictly within individual page boundaries, and BM25 scores independent chunks (`top_k=5`). When two parts of a single regulation sit in separate chunks or across adjacent pages (`p.44` + `p.45`), retrieving one chunk without its immediate neighbor omits half of a two-part question.
- **Fix & trade-off:** Keep `180w` chunks for focused retrieval, and expand the top 1–2 BM25 hits with their adjacent neighbor chunk (`chunk_index ± 1`, even across adjacent pages) before formatting the `4,200`-character prompt budget. This restores surrounding clause context without re-introducing noisy 450-word blocks.
