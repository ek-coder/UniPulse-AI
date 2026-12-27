# UniPulse AI

**A private, local-first AI university intelligence platform for academic governance, policy Q&A, student support analytics, and institutional benchmarking.**

UniPulse AI turns multi-page university regulations, circulars, and student datasets into **citation-verified answers**, **proactive student support insights**, **attendance policy simulations**, and **evidence-backed university readiness comparisons**—running **100% locally on your laptop** (4 GB VRAM such as GTX 1650 Ti, or CPU fallback) with **Ollama (`Qwen2.5-3B-Instruct`)** and no paid cloud LLM API required.

---

## Why UniPulse AI? (Use Cases)

Universities manage critical academic rules inside dense 40–100+ page handbooks while student attendance, internal marks, and advising records sit in separate spreadsheets. UniPulse AI unifies these workflows into one calm, daily-use workspace:

| Who Uses It | Real-World Use Case | Page |
| --- | --- | --- |
| **Academic Deans & Senate Committees** | Test how raising or relaxing minimum attendance (e.g., `75%` → `85%`) would affect each department *before* ratifying a new policy circular. | **Policy Simulator** |
| **Administrators & Registrars** | Ask natural-language questions across academic regulations, examination rules, and handbooks—with exact page citations and source passage previews. | **AI Assistant** |
| **Department Heads & Advisors** | Spot attendance drops, marks distributions, and exploratory support-review tiers across cohorts (`Low` / `Medium` / `High`), or import fresh semester CSVs without writing code. | **Academic Intelligence** |
| **Compliance & Policy Teams** | Upload newly issued PDFs/circulars, inspect extracted text page by page, and catch scanned image-only PDFs automatically instead of building silent empty indexes. | **Knowledge Base** |
| **Institutional Research & EdTech Teams** | Benchmark **25 private Indian universities** across 6 weighted digital/research/innovation dimensions with official websites, evidence links, dates checked, and explicit missing-evidence tracking. | **University Insights** |
| **Leadership (Monday-Morning View)** | Check total students, indexed policies, average attendance, support-review counts, and department snapshots in one place. | **Overview** |

> **Multi-university ready:** UniPulse AI ships with a genuine public university regulation PDF (`Anna University Academic Regulations 2023.pdf`, 51 pages) plus compatible synthetic records so it works immediately out of the box, and any university can upload its own PDFs and student CSVs without changing Python code.

---

## Product Pages & Capabilities

1. **Overview (`app.py`)**
   - Live KPI cards (`Students`, `Documents`, `Avg. attendance`, `Support review`), **Academic support distribution** chart, **Department attendance snapshot**, and a quick **Ask UniPulse** launcher with one-click policy prompts.
2. **AI Assistant (`pages/1_AI_Assistant.py`)**
   - Focused chat workspace with **📄 Sources** document scoping, SQLite-backed conversation history (`＋ New chat`), 4 starter prompt buttons, and inline clickable citations (`📄 Anna University Academic Regulations 2023.pdf · Page 21`) with expandable full-page previews.
   - Refuses honestly (`"I couldn't find adequate supporting evidence for that in the selected university documents."`) when evidence is missing.
3. **Knowledge Base (`pages/2_Knowledge_Base.py`)**
   - Drag-and-drop PDF upload with automatic extraction and indexing, live status badges (`Indexed`, `Processing`, `Failed`), search filter, page-by-page text inspector, and **explicit OCR warnings** for scanned/image-only PDFs.
4. **Academic Intelligence (`pages/3_Academic_Intelligence.py`)**
   - Department & semester filters, attendance band chart (`Below 60%`, `60–74%`, `75–84%`, `85–94%`, `95–100%`), marks histogram, department breakdown table, `scikit-learn` logistic support-tier indicator (`Low` / `Medium` / `High`) with documented model limitations, and **📤 Import Student CSV**.
5. **Policy Simulator (`pages/4_Policy_Simulator.py`)**
   - One-click policy presets (`70% Lenient`, `75% Baseline`, `80% Moderate`, `85% Strict`) + interactive threshold slider (`50%–95%`), proportional pass/fail split bar, net change vs. baseline, department-by-department grouped bar chart, and newly affected student table.
6. **University Insights (`pages/5_University_Insights.py`)**
   - Top-3 Readiness Podium, searchable & filterable leaderboard across **25 private Indian universities**, side-by-side multi-university dimension bar chart, Top 5 evidence-backed rationale + source-date inspector, and explicit **Missing Evidence** flags (never penalized as zero capability).

---

## How the AI & Verification Pipeline Works

```
PDF Upload ──▶ PyMuPDF Page Extraction (Scanned-PDF Guard) ──▶ Page-Anchored Chunks (180w / 40w overlap) ──▶ SQLite
                                                                                                             │
User Question ──▶ BM25 Retrieval + Coverage Gate (>= 0.35) ──▶ Local Qwen2.5-3B ──▶ Citation Verifier ──▶ Cited Answer / Refusal
```

### Runtime Modes (Local-First Design)
1. **Primary Mode — Local AI (`Ollama · qwen2.5:3b`)** (`Local AI online`): Runs completely locally on your laptop/desktop via `http://127.0.0.1:11434`. All PDF retrieval, Qwen2.5-3B generation, and [`verify_and_build_citations`](core/rag_pipeline.py) checks stay offline on your machine.
2. **Offline Fallback — Verified Passage Mode (Non-LLM)** (`Fallback mode (Ollama offline · non-LLM)`): When Ollama is stopped or unreachable, UniPulse AI clearly labels that no LLM is running and extracts only top-ranked verbatim sentences with page citations using the same BM25 coverage gate—never pretending extractive fallback is an LLM.

---

## Technology Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| **Frontend & Theme** | Streamlit, Custom CSS | Enterprise navy/indigo multi-page UI (`toolbarMode = "minimal"`) |
| **Backend** | Python 3.11+ | Application logic, RAG orchestration, and analytics |
| **Local LLM** | Qwen2.5-3B-Instruct via Ollama | Primary local grounded answer generation (`num_ctx=2048` for 4 GB VRAM GTX 1650 Ti) |
| **Retrieval** | BM25 (`rank-bm25`) | Clause-preserving lexical retrieval + query coverage gating |
| **PDF Processing** | PyMuPDF (`pymupdf`) | Page-numbered text extraction & scanned-PDF detection |
| **Database** | SQLite | Document metadata, page texts, chunks, and chat history |
| **Analytics & ML** | Pandas, NumPy, scikit-learn | Student KPIs, policy simulation, and logistic support indicator |
| **Charts** | Plotly | Interactive distributions, simulator impact, and university comparisons |
| **Testing & Eval** | Pytest, psutil, openpyxl | Unit tests and 25-question full-LLM RAG benchmark workbook |

---

## Quickstart (Fresh Laptop Setup with Ollama)

### 1. Clone & set up Python 3.11 environment

**Windows PowerShell:**
```powershell
git clone https://github.com/ek-coder/UniPulse-AI.git
cd UniPulse-AI
py -3.11 -m venv .venv
# If PowerShell blocks activation scripts, allow it for this session:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
git clone https://github.com/ek-coder/UniPulse-AI.git
cd UniPulse-AI
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Verify Ollama & pull `qwen2.5:3b`
```powershell
ollama --version
ollama pull qwen2.5:3b
ollama list
```

### 3. Start Ollama (Terminal 1) and launch UniPulse AI (Terminal 2)

**Terminal 1:**
```powershell
ollama serve
```

**Terminal 2:**
```powershell
cd UniPulse-AI
.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open the local URL shown by Streamlit and confirm **AI Assistant** displays **`Local AI online · qwen2.5:3b`**. On first launch, UniPulse AI automatically indexes the 3 bundled documents from `data/documents/`:
- `Anna University Academic Regulations 2023.pdf` (**51 pages**, genuine public B.E./B.Tech. regulations)
- `Student Handbook.pdf` (**20 pages**)
- `Examination Policy.pdf` (**18 pages**)

and loads `data/sample_students.csv` (1,000 synthetic student records) into SQLite (`data/unipulse.db`).

### Container Deployment (Docker with Bundled Ollama)
Includes [`Dockerfile`](Dockerfile), [`start.sh`](start.sh), and [`.dockerignore`](.dockerignore) bundling Ollama (`qwen2.5:3b`) and Streamlit on port `7860` (requires a host with `>= 4 GB` RAM):
```bash
docker build -t unipulse-ai .
docker run -p 7860:7860 unipulse-ai
```

---

## Using Your Own University Data (Zero Code Changes)

- **Policies & Handbooks:** Upload any searchable PDF on **Knowledge Base**.
- **Student Dataset:** Click **📤 Import Student CSV** on **Academic Intelligence** with:
  - **Required columns:** `student_id`, `department`, `attendance_pct`
  - **Optional columns:** `semester`, `internal_marks`, `external_marks`, `total_marks`, `credits_earned`, `assignments_submitted_pct`, `lms_engagement_score`

---

## Testing & Benchmark Results

### Automated Unit Tests (`pytest`)
```bash
pytest -v
```
Covers PDF page extraction, scanned-PDF rejection, BM25 retrieval accuracy, citation verification, fabricated-citation rejection, out-of-scope refusal, fallback behavior, CSV schema validation, policy simulation math, and university missing-evidence checks.

### 25-Question Full Local LLM Benchmark (`evaluation/benchmark.py`)
Evaluates the live `core/rag_pipeline.py` engine with **local Ollama (`qwen2.5:3b`)** across **25 original questions explicitly split into `10 easy`, `10 hard`, and `5 unanswerable`** (`evaluation/questions.csv`), exporting [`reports/evaluation_results.xlsx`](reports/evaluation_results.xlsx):

```bash
python evaluation/benchmark.py --mode full       # Required: end-to-end local Ollama (qwen2.5:3b)
python evaluation/benchmark.py --mode retrieval  # Fast retrieval + coverage-gate diagnostic
```

**Controlled Single-Variable Experiment** (*only `chunk_size_words` changes: `450` → `180`; overlap=`40`, `top_k=5`, `min_query_coverage=0.35`, `model=qwen2.5:3b`, and prompt are identical*):

| Metric (`--mode full`, `qwen2.5:3b`) | Before (`450w` chunks) | After (`180w` chunks) |
| --- | --- | --- |
| **Overall Accuracy (25 Qs)** | `76.0%` (`19/25`) | `76.0%` (`19/25`) |
| **Easy Accuracy (10 Qs)** | `80.0%` (`8/10`) | `60.0%` (`6/10`) |
| **Hard Accuracy (10 Qs)** | `60.0%` (`6/10`) | **`80.0%`** (`8/10`) |
| **Unanswerable Refusal (5 Qs)** | `100.0%` (`5/5`) | `100.0%` (`5/5`) |
| **Citation Page Hit (20 Answerable Qs)** | `80.0%` (`16/20`) | **`90.0%`** (`18/20`) |
| **Avg Keyword Recall (20 Answerable Qs)** | `0.558` | **`0.563`** |
| **Hallucination Rate (25 Qs)** | `0.0%` | `0.0%` |
| **Avg Response Time (`total / 25`)** | `10.13 s` | `31.58 s` |
| **Peak System RAM (Python + Ollama RSS)** | `212.1 MB` | `212.6 MB` |
| **Peak GPU VRAM** | `N/A (CPU-only host)` | `N/A (CPU-only host)` |

> **Measured takeaways:** Smaller `180w` chunks substantially improved complex multi-clause retrieval—lifting **Hard Accuracy (`60.0%` → `80.0%`)** and **Citation Page Hit (`80.0%` → `90.0%`)** with **`0.0%` hallucinations**—while surfacing three concrete failure patterns (bare `[1]` emission by the 3B model on `Q07`/`Q10`/`Q02`, `450w` context dilution refusals, and cross-page boundary splits) documented in [`evaluation/failure_analysis.md`](evaluation/failure_analysis.md). Peak GPU VRAM is reported separately from system RAM (`N/A` on the CPU-only measurement VM; GTX 1650 Ti 4 GB VRAM measurements populate automatically when `nvidia-smi` is present).

See [`evaluation/failure_analysis.md`](evaluation/failure_analysis.md) for failure root causes and fixes, [`reports/university_scoring.xlsx`](reports/university_scoring.xlsx) for the 25-university Part C evidence workbook, and [`reports/project_report.pdf`](reports/project_report.pdf) for the one-page summary report.

---

## Repository Structure

```plaintext
UniPulse-AI/
├── app.py                        # Main entry point, dark-navy sidebar & Overview dashboard
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Single-container Ollama (qwen2.5:3b) + Streamlit build
├── start.sh                      # Container entrypoint launching Ollama + Streamlit
├── Procfile                      # Cloud Run process definition
├── .streamlit/config.toml        # Theme palette & minimal toolbar config
├── pages/
│   ├── 1_AI_Assistant.py         # Grounded chat, source scoping, history & citations
│   ├── 2_Knowledge_Base.py       # Auto-indexing PDF upload, scanned-PDF guard & page preview
│   ├── 3_Academic_Intelligence.py# Filters, distributions, CSV import & support tiers
│   ├── 4_Policy_Simulator.py     # Presets, threshold slider & department impact analysis
│   └── 5_University_Insights.py  # Top-3 podium, 25-university leaderboard & comparison
├── core/
│   ├── config.py                 # RAG thresholds, runtime env & Streamlit secrets resolver
│   ├── llm.py                    # OllamaClient & OpenAICompatibleClient
│   ├── pdf_processor.py          # PyMuPDF extraction & ScannedPDFError detection
│   ├── chunker.py                # Page-preserving overlapping text chunker
│   ├── retriever.py              # BM25Okapi retriever with clause tokenization & coverage
│   ├── rag_pipeline.py           # Ingestion, retrieval gate, generation & citation verifier
│   └── database.py               # SQLite DAO for documents, pages, chunks & chat history
├── analytics/
│   ├── student_data.py           # CSV validation, bucketing & department aggregations
│   ├── risk_model.py             # Transparent logistic academic support tier classifier
│   ├── simulator.py              # Attendance threshold simulation engine
│   └── university_scoring.py     # Weighted scoring with explicit missing-evidence tracking
├── assets/
│   ├── logo.svg                  # Brand vector icon
│   └── styles.css                # Enterprise light-canvas & navy-sidebar design kit
├── data/
│   ├── sample_students.csv       # 1,000 synthetic student records
│   ├── universities.csv          # 25 private Indian universities with Part C evidence & URLs
│   └── documents/                # Anna Univ Regulations 2023 (51p public), Handbook (20p), Exam Policy (18p)
├── evaluation/
│   ├── questions.csv             # 25 evaluation questions (10 easy, 10 hard, 5 unanswerable)
│   ├── benchmark.py              # Single-variable (450w -> 180w) Qwen2.5-3B benchmark runner
│   ├── metrics.py                # Keyword recall, citation hit, psutil RAM & GPU VRAM helpers
│   └── failure_analysis.md       # Three failure patterns from real Qwen2.5-3B benchmark
├── reports/
│   ├── evaluation_results.xlsx   # Benchmark metrics & per-question outputs
│   ├── university_scoring.xlsx   # 25-university scores, rationale & missing-evidence audit
│   └── project_report.pdf        # One-page technical & submission summary
└── tests/
    ├── conftest.py
    ├── test_retrieval.py
    ├── test_citations.py
    └── test_simulator.py
```

---

## Responsible Use Disclaimers

- **Academic Support Indicators:** Exploratory advising signals derived from synthetic or imported metrics—never disciplinary judgments or automated examination eligibility rulings.
- **Policy Simulator:** Models threshold impact on current student records only; it does not predict future attendance or determine actual exam eligibility.
- **University Insights:** Missing public disclosures are flagged explicitly as `Missing` and excluded from denominators rather than treated as proof that an institution lacks capability.
