"""Benchmark script calling core/rag_pipeline.py on the 25 evaluation questions.

Supports two modes:
- --mode full (default when Ollama is running): Evaluates full end-to-end RAG
  (BM25 retrieval + Qwen2.5-3B-Instruct generation + citation verification).
- --mode retrieval: Evaluates BM25 retrieval, page hit rate, score gating, and
  unanswerable refusal precision directly through core/rag_pipeline.py components
  without requiring a live GPU/Ollama daemon.

Runs a controlled Before vs After comparison and writes reports/evaluation_results.xlsx.
"""

import argparse
from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config import DOCUMENTS_DIR, EVALUATION_DIR, RAGConfig, REFUSAL_MESSAGE, REPORTS_DIR
from core.database import Database
from core.llm import OllamaClient
from core.rag_pipeline import answer_question, seed_sample_documents
from core.retriever import BM25Retriever
from evaluation.metrics import citation_matches_expected, get_process_memory_mb, keyword_recall


def run_config_benchmark(
    label: str,
    config: RAGConfig,
    questions_df: pd.DataFrame,
    docs_dir: Path,
    mode: str = "full",
) -> pd.DataFrame:
    """Index documents under the given RAGConfig and evaluate all 25 questions."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / f"eval_{label}.db"
        db = Database(db_path=db_path)
        seed_sample_documents(db=db, docs_dir=docs_dir, config=config)
        client = OllamaClient(config)
        chunks = db.get_chunks()

        rows: List[Dict] = []
        for _, qrow in questions_df.iterrows():
            qid = str(qrow["question_id"])
            question = str(qrow["question"])
            answerable = str(qrow["answerable"]).strip().lower() == "true"
            expected_doc = str(qrow["expected_doc"])
            expected_page = int(qrow["expected_page"])
            expected_kw = "" if pd.isna(qrow["expected_keywords"]) else str(qrow["expected_keywords"])

            if mode == "full":
                resp = answer_question(
                    question=question,
                    db=db,
                    config=config,
                    llm_client=client,
                )
                cit_dicts = [c.to_dict() for c in resp.citations]
                ans_text = resp.answer
                refusal = resp.refusal
                grounded = resp.grounded
                top_score = resp.top_bm25_score
                latency_ms = resp.latency_ms
                notes = resp.verification_notes
            else:
                t0 = time.perf_counter()
                retriever = BM25Retriever(chunks)
                retrieved = retriever.retrieve(question, top_k=config.top_k)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                top_score = retrieved[0].score if retrieved else 0.0
                max_overlap = max((len(r.matched_terms) for r in retrieved), default=0)
                max_coverage = max((r.query_coverage for r in retrieved), default=0.0)

                if (
                    not retrieved
                    or top_score < config.min_bm25_score
                    or max_overlap < config.min_query_term_overlap
                    or max_coverage < config.min_query_coverage
                ):
                    refusal = True
                    grounded = False
                    ans_text = REFUSAL_MESSAGE
                    cit_dicts = []
                    notes = (
                        f"Retrieval gate refused (score={top_score:.2f}, "
                        f"overlap={max_overlap}, cov={max_coverage:.2f})."
                    )
                else:
                    refusal = False
                    grounded = True
                    ans_text = retrieved[0].chunk.text
                    cit_dicts = [
                        {
                            "doc_name": r.chunk.doc_name,
                            "page_number": r.chunk.page_number,
                            "score": round(r.score, 3),
                        }
                        for r in retrieved
                    ]
                    notes = f"Retrieval-only benchmark passed top-{len(cit_dicts)} passages."

            if answerable:
                kw_score = keyword_recall(ans_text, expected_kw)
                cit_hit = citation_matches_expected(cit_dicts, expected_doc, expected_page)
                correct = (not refusal) and (kw_score >= 0.5) and cit_hit
                hallucinated = (not refusal) and (not grounded or (kw_score == 0.0 and not cit_hit))
            else:
                kw_score = 1.0 if refusal else 0.0
                cit_hit = refusal
                correct = refusal
                hallucinated = not refusal

            rows.append(
                {
                    "mode": mode,
                    "config": label,
                    "question_id": qid,
                    "category": qrow["category"],
                    "answerable": answerable,
                    "question": question,
                    "expected_doc": expected_doc,
                    "expected_page": expected_page,
                    "answer": ans_text,
                    "cited_sources": "; ".join(f"{c['doc_name']} p.{c['page_number']}" for c in cit_dicts),
                    "refusal": refusal,
                    "grounded": grounded,
                    "keyword_recall": round(kw_score, 3),
                    "citation_page_hit": cit_hit,
                    "passed": correct,
                    "hallucinated": hallucinated,
                    "top_bm25_score": round(top_score, 3),
                    "latency_sec": round(latency_ms / 1000.0, 4),
                    "memory_mb": get_process_memory_mb(),
                    "verification_notes": notes,
                }
            )
        return pd.DataFrame(rows)


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    summaries = []
    for cfg_name, grp in df.groupby("config", sort=False):
        ans_grp = grp[grp["answerable"]]
        unans_grp = grp[~grp["answerable"]]
        summaries.append(
            {
                "Evaluation Mode": str(grp["mode"].iloc[0]),
                "Configuration": cfg_name,
                "Total Questions": len(grp),
                "Overall Pass Rate (%)": round(grp["passed"].mean() * 100.0, 1),
                "Answerable Accuracy (%)": round(ans_grp["passed"].mean() * 100.0, 1),
                "Citation Page Hit (%)": round(ans_grp["citation_page_hit"].mean() * 100.0, 1),
                "Avg Keyword Recall": round(ans_grp["keyword_recall"].mean(), 3),
                "Unanswerable Refusal Rate (%)": round(unans_grp["refusal"].mean() * 100.0, 1),
                "False Answer / Hallucination Rate (%)": round(grp["hallucinated"].mean() * 100.0, 1),
                "Avg Latency (s)": round(grp["latency_sec"].mean(), 4),
                "Peak Memory (MB)": round(grp["memory_mb"].max(), 1),
            }
        )
    return pd.DataFrame(summaries)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark UniPulse AI RAG engine.")
    parser.add_argument(
        "--mode",
        choices=["auto", "full", "retrieval"],
        default="auto",
        help="auto uses full Ollama mode when available, else retrieval+gate benchmark.",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=EVALUATION_DIR / "questions.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPORTS_DIR / "evaluation_results.xlsx",
    )
    args = parser.parse_args()

    status = OllamaClient().check_status(timeout=2.0)
    if args.mode == "auto":
        run_mode = "full" if (status.ollama_online and status.model_available) else "retrieval"
    else:
        run_mode = args.mode

    if run_mode == "full" and not (status.ollama_online and status.model_available):
        raise SystemExit(
            f"Ollama is required for --mode full ({status.status_label}: {status.detail}). "
            "Run with --mode retrieval or start Ollama with qwen2.5:3b."
        )

    questions_df = pd.read_csv(args.questions)

    baseline_cfg = RAGConfig(
        chunk_size_words=450,
        chunk_overlap_words=0,
        top_k=1,
        min_bm25_score=0.05,
        min_query_term_overlap=0,
        min_query_coverage=0.0,
    )
    improved_cfg = RAGConfig()  # Default tuned production configuration

    print(f"Running benchmark in '{run_mode}' mode across {len(questions_df)} questions...")
    df_base = run_config_benchmark("Before (Baseline)", baseline_cfg, questions_df, DOCUMENTS_DIR, mode=run_mode)
    df_imp = run_config_benchmark("After (Tuned RAG)", improved_cfg, questions_df, DOCUMENTS_DIR, mode=run_mode)

    combined = pd.concat([df_base, df_imp], ignore_index=True)
    summary = summarize_results(combined)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary Comparison", index=False)
        df_imp.to_excel(writer, sheet_name="After (Tuned RAG)", index=False)
        df_base.to_excel(writer, sheet_name="Before (Baseline)", index=False)

    print("\n=== Benchmark Summary ===")
    print(summary.to_string(index=False))
    print(f"\nSaved evaluation workbook to: {args.output}")


if __name__ == "__main__":
    main()
