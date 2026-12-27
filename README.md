# UniPulse AI

**A private, local-first AI-powered university intelligence platform.**

UniPulse AI helps university administrators search academic regulations with page-level citations, manage PDF knowledge bases, analyze student attendance and support indicators, simulate attendance policy changes, and benchmark institutional readiness across 25 private Indian universities—without paid cloud LLM APIs.

---

## Core Workflows

| Page | Capability |
| --- | --- |
| **Overview** (`app.py`) | Live KPI summary (students, indexed documents, avg. attendance, support review), support tier chart, and quick Ask UniPulse launcher |
| **AI Assistant** (`pages/1_AI_Assistant.py`) | Focused document-grounded chat with document multi-select, SQLite chat history, clickable page citations, source passage previews, and honest refusal when evidence is missing |
| **Knowledge Base** (`pages/2_Knowledge_Base.py`) | Upload PDFs, inspect extracted pages, filter/remove documents, and surface clear warnings for scanned image-only PDFs |
| **Academic Intelligence** (`pages/3_Academic_Intelligence.py`) | Department/semester filters, attendance & marks distributions, department breakdown, transparent support indicator table, and compatible CSV import |
| **Policy Simulator** (`pages/4_Policy_Simulator.py`) | Interactive minimum-attendance threshold slider compared against the 75% baseline, department impact chart, and newly affected student view |
| **University Insights** (`pages/5_University_Insights.py`) | 25 private Indian universities scored across 6 weighted dimensions with explicit missing-evidence tracking, side-by-side comparison, and top-5 rationale |

---

## Quickstart (Windows / Linux · Local Ollama)

### 1. Prerequisites
- Python **3.11+**
- [Ollama](https://ollama.com/) installed locally (tuned for 4 GB VRAM GPUs such as GTX 1650 Ti with `num_ctx=2048`, or automatic CPU fallback)

### 2. Pull the local model
```bash
ollama pull qwen2.5:3b
ollama serve
```

### 3. Install Python dependencies
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Launch UniPulse AI
```bash
streamlit run app.py
```

On first launch, UniPulse AI automatically indexes the sample PDFs in `data/documents/` (`Academic Regulations.pdf`, `Student Handbook.pdf`, `Examination Policy.pdf`) into a local SQLite database (`data/unipulse.db`) and loads `data/sample_students.csv` (1,000 synthetic records).

---

## Deploy Live (Free & Docker Options)

### Option 1: Free 100% Public Hosting — Streamlit Community Cloud (24/7 Free LLM Fallback or Ollama Tunnel)
- Deploy `ek-coder/UniPulse-AI` (`main` branch, main file `app.py`) for **$0** at `https://share.streamlit.io`.
- **24/7 Generative AI for all visitors (recommended for public demos):** Add a free-tier OpenAI-compatible key (e.g. from Groq or OpenRouter, no credit card required) in Streamlit Cloud **App Settings → Secrets**:
  ```toml
  UNIPULSE_CLOUD_API_KEY = "your-free-api-key"
  UNIPULSE_CLOUD_API_URL = "https://api.groq.com/openai/v1"
  UNIPULSE_CLOUD_MODEL = "llama-3.1-8b-instant"
  ```
  Local Ollama (`qwen2.5:3b`) is always tried first; when Ollama is offline, the app seamlessly uses this verified cloud fallback while keeping the exact same BM25 retrieval gate and citation verifier.
- **Or tunnel your laptop's Ollama (`qwen2.5:3b`):**
  1. On your laptop, run `ollama serve` and expose it via a free temporary tunnel: `cloudflared tunnel --url http://localhost:11434`.
  2. Paste the generated HTTPS tunnel URL into **Ollama runtime endpoint** on the AI Assistant page (or set `UNIPULSE_OLLAMA_URL` in Streamlit Cloud Secrets).

### Option 2: Single-Container Docker (`Ollama + Streamlit` together)
Includes [`Dockerfile`](Dockerfile), [`start.sh`](start.sh), and [`.dockerignore`](.dockerignore) bundling Ollama (`qwen2.5:3b`) and Streamlit on port `7860` (requires a host with >= 4 GB RAM such as local Docker, a VPS, Hugging Face PRO Docker Spaces, or Cloud Run with >= 4 GiB RAM):
```bash
docker build -t unipulse-ai .
docker run -p 7860:7860 unipulse-ai
```

---

## Using Your Own University Data (No Code Changes)

- **Documents:** Upload any searchable university handbook, circular, or regulation PDF directly on the **Knowledge Base** page.
- **Student Records:** Upload a compatible CSV on **Academic Intelligence** containing at minimum:
  - `student_id`, `department`, `attendance_pct`
  - Optional: `semester`, `internal_marks`, `external_marks`, `total_marks`, `credits_earned`, `assignments_submitted_pct`, `lms_engagement_score`

---

## Testing & Evaluation

### Run unit tests
```bash
pytest -v
```

### Run the 25-question RAG benchmark
Calls `core/rag_pipeline.py` directly (the same engine used by the web app) and exports `reports/evaluation_results.xlsx`:
```bash
# Full end-to-end benchmark with local Ollama (qwen2.5:3b):
python evaluation/benchmark.py --mode full

# Fast retrieval & refusal-gate benchmark without Ollama running:
python evaluation/benchmark.py --mode retrieval
```

---

## Repository Structure

```plaintext
UniPulse-AI/
├── app.py
├── requirements.txt
├── .streamlit/config.toml
├── pages/
│   ├── 1_AI_Assistant.py
│   ├── 2_Knowledge_Base.py
│   ├── 3_Academic_Intelligence.py
│   ├── 4_Policy_Simulator.py
│   └── 5_University_Insights.py
├── core/
│   ├── config.py
│   ├── llm.py
│   ├── pdf_processor.py
│   ├── chunker.py
│   ├── retriever.py
│   ├── rag_pipeline.py
│   └── database.py
├── analytics/
│   ├── student_data.py
│   ├── risk_model.py
│   ├── simulator.py
│   └── university_scoring.py
├── assets/
│   ├── logo.svg
│   └── styles.css
├── data/
│   ├── sample_students.csv
│   ├── universities.csv
│   └── documents/
├── evaluation/
│   ├── questions.csv
│   ├── benchmark.py
│   ├── metrics.py
│   └── failure_analysis.md
├── reports/
│   ├── evaluation_results.xlsx
│   ├── university_scoring.xlsx
│   └── project_report.pdf
└── tests/
    ├── conftest.py
    ├── test_retrieval.py
    ├── test_citations.py
    └── test_simulator.py
```

---

## Responsible Use Disclaimers

- **Academic Support Indicators:** Exploratory guidance for proactive advising—never disciplinary decisions or automated exam eligibility rulings.
- **Policy Simulator:** Calculates threshold impact over current records; does not forecast future attendance or determine actual exam eligibility.
- **University Insights:** Missing public disclosures are flagged explicitly as `Missing` and excluded from denominators rather than penalized as zero capability.
