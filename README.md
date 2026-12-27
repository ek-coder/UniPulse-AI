# UniPulse AI

**A private, AI-powered university intelligence platform for academic governance, policy Q&A, student support analytics, and institutional benchmarking.**

UniPulse AI turns multi-page university regulations, circulars, and student datasets into **citation-verified answers**, **proactive student support insights**, **attendance policy simulations**, and **evidence-backed university readiness comparisons**—designed to run privately on consumer hardware (4 GB VRAM) with local Ollama (`Qwen2.5-3B-Instruct`), or seamlessly in the cloud with a free OpenAI-compatible API fallback or verified passage extraction.

---

## Why UniPulse AI? (Use Cases)

Universities manage critical academic rules inside dense 40–100+ page handbooks while student attendance, internal marks, and advising records sit in separate spreadsheets. UniPulse AI unifies these workflows into one calm, daily-use workspace:

| Who Uses It | Real-World Use Case | Page |
| --- | --- | --- |
| **Academic Deans & Senate Committees** | Test how raising or relaxing minimum attendance (e.g., `75%` → `85%`) would affect each department *before* ratifying a new policy circular. | **Policy Simulator** |
| **Administrators & Registrars** | Ask natural-language questions across academic regulations, examination rules, and handbooks—with exact page citations and source passage previews. | **AI Assistant** |
| **Department Heads & Advisors** | Spot attendance drops, marks distributions, and exploratory support-review tiers across cohorts (`Low` / `Medium` / `High`), or import fresh semester CSVs without writing code. | **Academic Intelligence** |
| **Compliance & Policy Teams** | Upload newly issued PDFs/circulars, inspect extracted text page by page, and catch scanned image-only PDFs automatically instead of building silent empty indexes. | **Knowledge Base** |
| **Institutional Research & EdTech Teams** | Benchmark **25 private Indian universities** across 6 weighted digital/research/innovation dimensions with explicit missing-evidence tracking. | **University Insights** |
| **Leadership (Monday-Morning View)** | Check total students, indexed policies, average attendance, support-review counts, and department snapshots in one place. | **Overview** |

> **Multi-university ready:** UniPulse AI ships with synthetic/public sample data so it works immediately out of the box, and any university can upload its own PDFs and compatible student CSVs without changing a single line of Python code.

---

## Product Pages & Capabilities

1. **Overview (`app.py`)**
   - Live KPI cards (`Students`, `Documents`, `Avg. attendance`, `Support review`), **Academic support distribution** chart, **Department attendance snapshot**, and a quick **Ask UniPulse** launcher with one-click policy prompts.
2. **AI Assistant (`pages/1_AI_Assistant.py`)**
   - Focused chat workspace with **📄 Sources** document scoping, SQLite-backed conversation history (`＋ New chat`), 4 starter prompt buttons, and inline clickable citations (`📄 Academic Regulations.pdf · Page 24`) with expandable full-page previews.
   - Refuses honestly (`"I couldn't find adequate supporting evidence for that in the selected university documents."`) when evidence is missing.
3. **Knowledge Base (`pages/2_Knowledge_Base.py`)**
   - Drag-and-drop PDF upload with automatic extraction and indexing, live status badges (`Indexed`, `Processing`, `Failed`), search filter, page-by-page text inspector, and **explicit OCR warnings** for scanned/image-only PDFs.
4. **Academic Intelligence (`pages/3_Academic_Intelligence.py`)**
   - Department & semester filters, attendance band chart (`Below 60%`, `60–74%`, `75–84%`, `85–94%`, `95–100%`), marks histogram, department breakdown table, `scikit-learn` logistic support-tier indicator (`Low` / `Medium` / `High`) with documented model limitations, and **📤 Import Student CSV**.
5. **Policy Simulator (`pages/4_Policy_Simulator.py`)**
   - One-click policy presets (`70% Lenient`, `75% Baseline`, `80% Moderate`, `85% Strict`) + interactive threshold slider (`50%–95%`), proportional pass/fail split bar, net change vs. baseline, department-by-department grouped bar chart, and newly affected student table.
6. **University Insights (`pages/5_University_Insights.py`)**
   - Top-3 Readiness Podium, searchable & filterable leaderboard across **25 private Indian universities**, side-by-side multi-university dimension bar chart, Top 5 rationale + source-date inspector, and explicit **Missing Evidence** flags (never penalized as zero capability).

---

## How the AI & Verification Pipeline Works

```
PDF Upload ──▶ PyMuPDF Page Extraction (Scanned-PDF Guard) ──▶ Page-Anchored Chunks (180w / 40w overlap) ──▶ SQLite
                                                                                                             │
User Question ──▶ BM25 Retrieval + Coverage Gate (>= 0.35) ──▶ Grounded Generation ──▶ Citation Verifier ──▶ Cited Answer / Honest Refusal
```

### Three Automatic Runtime Modes
UniPulse AI selects the best available grounded generator in order—using the exact same BM25 retriever, refusal gate, and [`verify_and_build_citations`](core/rag_pipeline.py) verifier in every mode:
1. **Local AI (`Ollama · qwen2.5:3b`)** — Primary mode on your laptop/desktop (`Local AI online`). Keeps 100% of inference offline on your machine.
2. **Cloud AI Fallback (Free OpenAI-compatible API)** — Optional 24/7 mode for hosted deployments (`Cloud AI online`) via `UNIPULSE_CLOUD_API_KEY` (e.g., Groq or OpenRouter free tier).
3. **Verified Passage Mode** — Zero-dependency fallback (`Verified passage mode`) that synthesizes grounded answers directly from top-ranked verified sentences with page citations when no LLM endpoint is reachable.

---

## Technology Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| **Frontend & Theme** | Streamlit, Custom CSS | Enterprise navy/indigo multi-page UI (`toolbarMode = "minimal"`) |
| **Backend** | Python 3.11+ | Application logic, RAG orchestration, and analytics |
| **Local LLM** | Qwen2.5-3B-Instruct via Ollama | Local grounded answer generation (`num_ctx=2048` for 4 GB VRAM GPUs like GTX 1650 Ti) |
| **Cloud Fallback (Opt.)** | OpenAI-compatible HTTP client | Optional 24/7 free-tier LLM fallback (`Groq` / `OpenRouter`) |
| **Retrieval** | BM25 (`rank-bm25`) | Clause-preserving lexical retrieval + query coverage gating |
| **PDF Processing** | PyMuPDF (`pymupdf`) | Page-numbered text extraction & scanned-PDF detection |
| **Database** | SQLite | Document metadata, page texts, chunks, and chat history |
| **Analytics & ML** | Pandas, NumPy, scikit-learn | Student KPIs, policy simulation, and logistic support indicator |
| **Charts** | Plotly | Interactive distributions, simulator impact, and university comparisons |
| **Testing & Eval** | Pytest, psutil, openpyxl | Unit tests and 25-question RAG benchmark workbook |

---

## Quickstart (Local Laptop with Ollama)

### 1. Pull & start the local model
```bash
ollama pull qwen2.5:3b
ollama serve
```

### 2. Clone & install dependencies
```bash
git clone https://github.com/ek-coder/UniPulse-AI.git
cd UniPulse-AI
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the application
```bash
streamlit run app.py
```

On first launch, UniPulse AI automatically seeds the 3 sample PDFs from `data/documents/` (`Academic Regulations.pdf` — 48 pages, `Student Handbook.pdf` — 20 pages, `Examination Policy.pdf` — 18 pages) into SQLite (`data/unipulse.db`) and loads `data/sample_students.csv` (1,000 synthetic students).

---

## Deploying Live

### Option 1: Streamlit Community Cloud (Free Public Hosting)
1. Deploy `ek-coder/UniPulse-AI` (`main` branch, main file `app.py`) at **https://share.streamlit.io**.
2. To enable 24/7 generative AI for all visitors, add a free API key in **App Settings → Secrets**:
   ```toml
   UNIPULSE_CLOUD_API_KEY = "your-free-api-key"
   UNIPULSE_CLOUD_API_URL = "https://api.groq.com/openai/v1"
   UNIPULSE_CLOUD_MODEL = "llama-3.1-8b-instant"
   ```
   *(Or tunnel your laptop's Ollama with `cloudflared tunnel --url http://localhost:11434` and paste the URL into **AI Assistant → ⚙** or `UNIPULSE_OLLAMA_URL` in Secrets.)*

### Option 2: Single-Container Docker (`Ollama + Streamlit`)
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

### Automated Unit Tests (`12/12` passing)
```bash
pytest -v
```
Covers PDF page extraction, scanned-PDF rejection, BM25 retrieval accuracy, citation verification, fabricated-citation rejection, out-of-scope refusal, cloud & extractive fallbacks, CSV schema validation, policy simulation math, and university missing-evidence scoring.

### 25-Question RAG Evaluation (`evaluation/benchmark.py`)
Evaluates the real `core/rag_pipeline.py` engine across **20 policy questions + 5 unanswerable questions** (`evaluation/questions.csv`) and exports [`reports/evaluation_results.xlsx`](reports/evaluation_results.xlsx):

```bash
python evaluation/benchmark.py --mode full       # End-to-end with local Ollama (qwen2.5:3b)
python evaluation/benchmark.py --mode retrieval  # Retrieval + coverage-gate benchmark
```

| Configuration (`retrieval` mode) | Overall Pass | Citation Page Hit (Q01–Q20) | Unanswerable Refusal (Q21–Q25) | False Answer Rate | Peak RAM |
| --- | --- | --- | --- | --- | --- |
| **Before** (Baseline: 450w chunks, `top_k=1`, no coverage gate) | `80.0%` | `100.0%` | `0.0%` (0/5) | `20.0%` | `174.1 MB` |
| **After** (Tuned: 180w/40ov chunks, `top_k=5`, `coverage >= 0.35`) | **`100.0%`** | **`100.0%`** | **`100.0%`** (5/5) | **`0.0%`** | `174.2 MB` |

See [`evaluation/failure_analysis.md`](evaluation/failure_analysis.md) for detailed root-cause analysis and fixes, [`reports/university_scoring.xlsx`](reports/university_scoring.xlsx) for the 25-university workbook, and [`reports/project_report.pdf`](reports/project_report.pdf) for the one-page summary report.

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
│   ├── universities.csv          # 25 private Indian universities with public evidence
│   └── documents/                # Bundled Academic Regulations (48p), Handbook (20p), Exam Policy (18p)
├── evaluation/
│   ├── questions.csv             # 25 evaluation questions (20 answerable + 5 unanswerable)
│   ├── benchmark.py              # Before/After experiment runner exporting Excel reports
│   ├── metrics.py                # Keyword recall, citation hit & psutil memory helpers
│   └── failure_analysis.md       # Three failure patterns and architectural fixes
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
